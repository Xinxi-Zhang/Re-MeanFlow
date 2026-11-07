# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for DiT.
"""
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.nn.functional import adaptive_avg_pool2d
from pytorch_fid.inception import InceptionV3
from sit_models import SiT_models
import argparse
import json
import logging
import os
from accelerate import Accelerator
from meanflow import MeanFlow
from flowmatching import Flow
from models import DiT_models
from diffusers.models import AutoencoderKL
import torchvision
from torchvision import transforms
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import wandb
import numpy as np
import random
import torch.distributed as dist
from pytorch_fid.fid_score import calculate_frechet_distance 

#################################################################################
#                             Training Helper Functions                         #
#################################################################################

def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger

class ImageNetDataset(Dataset):
    def __init__(self, data_path, flip=True):
        self.data_path = data_path
        
        json_path = os.path.join(data_path, "dataset.json")
        with open(json_path, "r") as f:
            self.meta_data = json.load(f)["labels"]
        
        self.flip = flip
    
    def __len__(self):
        return len(self.meta_data)
    
    def __getitem__(self, idx):
        if self.flip:
            image_path = self.meta_data[idx]["latent_flip"]
        else:
            image_path = self.meta_data[idx]["latent"]

        image = torch.from_numpy(np.load(image_path)).squeeze(0)

        label = self.meta_data[idx]["label"]

        return image, label, image_path

class ImageNetDataset_missing(Dataset):
    def __init__(self, data_path, flip=True):
        
        with open(data_path, "r") as f:
            self.meta_data = json.load(f)
    
    def __len__(self):
        return len(self.meta_data)
    
    def __getitem__(self, idx):
        image_path = self.meta_data[idx]["image_path"]

        image = torch.from_numpy(np.load(image_path)).squeeze(0)

        label = self.meta_data[idx]["label"]

        return image, label, image_path

#################################################################################
#                                  Training Loop                                #
#################################################################################


def main(args):
    data_folder = args.data_path
    #########################################################
    # 0. Setup 
    #########################################################0
    # set the seed
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    torch.backends.cuda.matmul.allow_tf32 = True  # True: fast but may lead to some small numerical differences
    torch.set_grad_enabled(False)

    if "RANK" not in os.environ: # for debug
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "29500"

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.seed + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}, device={device}.")

    target_folder = f"{data_folder}/{args.data_type}_{args.model_size}_noise"
    if rank == 0:
        # check dirs
        os.makedirs(target_folder, exist_ok=True)

        logger = create_logger(data_folder)
        logger.info(f"Noise directory created at {target_folder}")

        if args.wandb:
            wandb_run = wandb.init(
                entity=os.environ.get("WANDB_ENTITY"),
                project="consistency training",
                name=f"{args.data_type}_noise",
                group="meanflow_archive",
                config=vars(args),
            )

    #########################################################
    # 1. Load model
    #########################################################
    # Create model:
    if args.model_type == "meanflow": #TODO need to fix
        model = SiT_models[args.model](
            input_size=args.latent_size,
            in_channels=args.in_channels,
            num_classes=args.num_classes,
            use_r=True,
            delta_t=args.delta_t
        )
    elif args.model_type == "sit":
        model = SiT_models[args.model](
            input_size=args.latent_size,
            in_channels=args.in_channels,
            num_classes=args.num_classes,
            use_r=False,
            flip=args.flip_t
        )
    # Note that parameter initialization is done within the DiT constructor
    model = model.to(device)
    model.eval()

    # load vae
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    ckpt = torch.load(args.ckpt_path, map_location="cuda", weights_only=False)
    if args.model_size != "XL":
        ckpt = ckpt["ema"]
    model.load_state_dict(ckpt, strict=False)

    meanflow = Flow(model,
                    image_size=args.latent_size,
                    in_channel=args.in_channels,
                    p_std=args.p_std,
                    p_mean=args.p_mean,
                    consistency_ratio=args.consistency_ratio,
                    jvp_api=args.jvp_api,
                    w=1.0,
                    p=args.p,
                    t_r_schedule=args.t_r_schedule,
                    random_cfg=args.random_cfg)

    if args.missing_mode:
        ds = ImageNetDataset_missing(args.missing_path, flip=args.data_type == "flip")
    else:
        ds = ImageNetDataset(data_folder, flip=args.data_type == "flip")

    dist.barrier()
    sampler = DistributedSampler(ds, num_replicas=dist.get_world_size(), rank=rank)
    loader = DataLoader(
        ds,
        batch_size=args.bs,
        shuffle=False,
        num_workers=4,
        drop_last=False,
        sampler=sampler,
        pin_memory=True,
    )

    epoch = 0
    # sample the data
    for batch in tqdm(loader, desc="Loading data") if rank == 0 else loader:
        latent, label, image_path = batch
        latent = latent.to(device)
        
        latent_noise= meanflow.sample_sit_cfg_reverse(model, class_idx=label, w=1.0, n=latent, device=device, sampling_steps=args.sampling_steps)
        
        for path, idx in zip(image_path, range(len(image_path))):
            sub_path = os.path.join(path.split("/")[-2], path.split("/")[-1])
            os.makedirs(os.path.join(target_folder, path.split("/")[-2]), exist_ok=True)
            latent_path = os.path.join(target_folder, sub_path)

            np.save(latent_path, latent_noise[idx].cpu().numpy())
        
        if epoch % 1 == 0 and rank == 0:
            samples = vae.decode(latent[:16] / 0.18215).sample
            torchvision.utils.save_image(samples, f"{data_folder}/{args.data_type}_{args.model_size}_samples.png", nrow=4, normalize=True, value_range=(-1, 1))
            noise = vae.decode(latent_noise[:16] / 0.18215).sample
            torchvision.utils.save_image(noise, f"{data_folder}/{args.data_type}_{args.model_size}_noise.png", nrow=4, normalize=True, value_range=(-1, 1))
            
            denoise = meanflow.sample_sit_cfg(model, class_idx=label[:16], w=1.0, n=latent_noise[:16], device=device)
            denoise = vae.decode(denoise / 0.18215).sample
            torchvision.utils.save_image(denoise, f"{data_folder}/{args.data_type}_{args.model_size}_denoise.png", nrow=4, normalize=True, value_range=(-1, 1))

            if args.wandb:
                wandb_log = {}
                wandb_log[f"samples"] = wandb.Image(f"{data_folder}/{args.data_type}_{args.model_size}_samples.png")
                wandb_log[f"noise"] = wandb.Image(f"{data_folder}/{args.data_type}_{args.model_size}_noise.png")
                wandb_log[f"denoise"] = wandb.Image(f"{data_folder}/{args.data_type}_{args.model_size}_denoise.png")
                wandb_log[f"image_path"] = image_path[0]
                wandb_run.log(wandb_log)
        
        epoch += 1
   
    dist.barrier()
    if rank == 0:
        logger.info("Done!")
        if args.wandb:
            wandb_run.finish()
    
    dist.destroy_process_group()


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()

    # data args
    parser.add_argument("--data_path", type=str, default="data/imagenet_256/vae_latents")
    parser.add_argument("--data_type", type=str, choices=["original", "flip"], default="original")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_size", type=str, default="XL")
    parser.add_argument("--missing_mode", action="store_true")
    parser.add_argument("--missing_path", type=str, default="data/missing_paths.json")


    # model args
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()) + list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--model_type", type=str, choices=["meanflow", "sit"], default="sit")
    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--ckpt_path", type=str, default="pretrained_models/SiT-XL-2-256x256.pt")
    #parser.add_argument("--ckpt_path", type=str, default="pretrained_models/SiT-XL-2-256x256.pt")
    parser.add_argument("--delta_t", action="store_true")
    parser.add_argument("--flip_t", action="store_true")
    parser.add_argument("--sampling_steps", type=int, default=256)

    # meanflow args
    parser.add_argument("--t_r_schedule", type=str, choices=["uniform", "linear", "cosine"], default="uniform")
    parser.add_argument("--p_std", type=float, default=0.1)
    parser.add_argument("--p_mean", type=float, default=-0.4)
    parser.add_argument("--consistency_ratio", type=float, default=0.25)
    parser.add_argument("--jvp_api", type=str, default="autograd")
    parser.add_argument("--p", type=float, default=2.0)
    parser.add_argument("--ws", type=float, nargs='+', default=[1.0, 1.5, 3.0])
    parser.add_argument("--sample_method", type=str, choices=["meanflow", "sit"], default="meanflow")
    parser.add_argument("--random_cfg", action="store_true")

    args = parser.parse_args()
    with torch.no_grad():
        main(args)
