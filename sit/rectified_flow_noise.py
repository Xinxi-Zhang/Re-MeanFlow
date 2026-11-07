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
from sit_models import SiT_models
import argparse
import json
import logging
import os
from flowmatching import Flow
from models import DiT_models
from diffusers.models import AutoencoderKL
import torchvision
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import wandb
import numpy as np
import torch.distributed as dist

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
    def __init__(self, data_path, target_path, reverse=False):
        self.data_path = data_path
        
        json_path = os.path.join(data_path, "dataset.json")
        with open(json_path, "r") as f:
            self.meta_data = json.load(f)["labels"]
        
        if reverse:
            self.meta_data = self.meta_data[::-1]
        
        self.target_path = target_path
    
    def __len__(self):
        return len(self.meta_data)
    
    def __getitem__(self, idx):
        image_path = "/".join(self.meta_data[idx]["latent"].split("/")[-2:])
        target_path = os.path.join(self.target_path, image_path)

        missing = 0 if os.path.exists(target_path) else 1

        label = self.meta_data[idx]["label"]

        return label, image_path, missing

#################################################################################
#                                  Training Loop                                #
#################################################################################


def main(args):
    data_folder = args.output_path or args.data_path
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
    seed = torch.randint(1, 10000, (1,)).item()
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}, device={device}.")

    target_folder = f"{data_folder}/RE_{args.data_round}"
    if rank == 0:
        # check dirs
        os.makedirs(target_folder, exist_ok=True)

        logger = create_logger(data_folder)
        logger.info(f"Noise directory created at {target_folder}")

        if args.wandb:
            wandb_run = wandb.init(
                entity=os.environ.get("WANDB_ENTITY"),
                project="Re-MeanFlow",
                name=f"{args.data_round}_noise",
                group="RE_256",
                config=vars(args),
            )

    #########################################################
    # 1. Load model
    #########################################################
    # Create model:
    model = SiT_models[args.model](
            input_size=args.latent_size,
            in_channels=args.in_channels,
            num_classes=args.num_classes,
            use_r=False,
            flip=True
        )
    # Note that parameter initialization is done within the DiT constructor
    model = model.to(device)
    model.eval()

    # load vae
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    ckpt = torch.load(args.ckpt_path, map_location="cuda", weights_only=False)
    model.load_state_dict(ckpt)
    del ckpt
    torch.cuda.empty_cache()

    meanflow = Flow(model,
                    image_size=args.latent_size,
                    in_channel=args.in_channels)

    ds = ImageNetDataset(args.data_path, target_path=target_folder, reverse=args.reverse)

    dist.barrier()
    sampler = DistributedSampler(ds, num_replicas=dist.get_world_size(), rank=rank, shuffle=True if args.shuffle else False)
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
        label, image_path, missing = batch

        if missing.sum() == 0:
            continue
        
        label = label[missing.bool()]
        image_path = [p for p,m in zip(image_path, missing) if m == 1]

        label = label.to(device)
        bs = label.shape[0]
        n = torch.randn(bs, args.in_channels, args.latent_size, args.latent_size, device=device).to(device)
        
        latent= meanflow.sample_sit_cfg(model, class_idx=label, w=1.5, n=n, device=device)
        
        for path, idx in zip(image_path, range(len(image_path))):
            sub_path = os.path.join(target_folder, path.split("/")[0])
            os.makedirs(os.path.join(target_folder, sub_path), exist_ok=True)
            latent_path = os.path.join(target_folder, path)
            noise_path = latent_path.replace(".npy", "_noise.npy")
            label_path = latent_path.replace(".npy", "_label.npy")

            np.save(latent_path, latent[idx].cpu().numpy())
            np.save(noise_path, n[idx].cpu().numpy())
            np.save(label_path, label[idx].cpu().numpy())
            
        if epoch % 1 == 0 and rank == 0:
            samples = vae.decode(latent[:16] / 0.18215).sample
            torchvision.utils.save_image(samples, f"{data_folder}/{args.data_round}_samples.png", nrow=4, normalize=True, value_range=(-1, 1))
            noise = vae.decode(n[:16] / 0.18215).sample
            torchvision.utils.save_image(noise, f"{data_folder}/{args.data_round}_noise.png", nrow=4, normalize=True, value_range=(-1, 1))
            
            denoise = meanflow.sample_sit_cfg(model, class_idx=label[:16], w=1.0, n=n[:16], device=device)
            denoise = vae.decode(denoise / 0.18215).sample
            torchvision.utils.save_image(denoise, f"{data_folder}/{args.data_round}_denoise.png", nrow=4, normalize=True, value_range=(-1, 1))

            if args.wandb:
                wandb_log = {}
                wandb_log[f"samples"] = wandb.Image(f"{data_folder}/{args.data_round}_samples.png")
                wandb_log[f"noise"] = wandb.Image(f"{data_folder}/{args.data_round}_noise.png")
                wandb_log[f"denoise"] = wandb.Image(f"{data_folder}/{args.data_round}_denoise.png")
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
    parser.add_argument("--output_path", type=str, default=None, help="Parent directory for RE_<round>; defaults to data_path")
    parser.add_argument("--data_round", type=int, default=1)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_size", type=str, default="XL")
    parser.add_argument("--missing_mode", action="store_true")
    parser.add_argument("--missing_path", type=str, default="data/missing_paths.json")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    
    # model args
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()) + list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--model_type", type=str, choices=["meanflow", "sit"], default="sit")
    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--ckpt_path", type=str, default="pretrained_models/SiT-XL-2-256x256.pt")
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
