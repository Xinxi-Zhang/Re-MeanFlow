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

plot_classes = [471, 720, 114, 752, 523, 427, 937, 698, 729, 741, 161, 199, 199, 798, 923, 814]

#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    #########################################################
    # 0. Setup 
    #########################################################0
    # set the seed
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    torch.backends.cuda.matmul.allow_tf32 = True  # True: fast but may lead to some small numerical differences
    torch.set_grad_enabled(False)

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.seed + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}, device={device}.")

    experiment_dir = f"{args.results_dir}/{args.exp_name}"  # Create an experiment folder
    # checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
    eval_dir = f"{experiment_dir}/eval"
    if rank == 0:
        # check dirs
        os.makedirs(eval_dir, exist_ok=True)
    #     assert os.path.exists(checkpoint_dir), f"Checkpoint directory {checkpoint_dir} does not exist"

    #     logger = create_logger(eval_dir)
    #     logger.info(f"Evaluation directory created at {eval_dir}")

    if rank == 0 and args.wandb:
        wandb_run = wandb.init(
            entity=os.environ.get("WANDB_ENTITY"), project="Re-MeanFlow",
            name=f"{args.exp_name}_eval", group=args.exp_group, config=vars(args),
        )

    #########################################################
    # 1. Load model
    #########################################################
    # load v3
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[args.v3_dims]
    v3_model = InceptionV3([block_idx]).to(device)
    fid_stats = np.load(args.fid_stats_path)
    real_mu = fid_stats['mu']
    real_sigma = fid_stats['sigma']

    # Create model:
    if args.model_type == "meanflow": #TODO need to fix
        model = SiT_models[args.model](
            input_size=args.latent_size,
            in_channels=args.in_channels,
            num_classes=args.num_classes,
            use_r=True,
            delta_t=args.delta_t,
            flip=args.flip_t
        )
    elif args.model_type == "sit":
        model = SiT_models[args.model](
            input_size=args.latent_size,
            in_channels=args.in_channels,
            num_classes=args.num_classes,
            use_r=False
        )
    # Note that parameter initialization is done within the DiT constructor
    model = model.to(device)
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    model.eval()
    vae.eval()
    v3_model.eval()
    #model, vae, v3_model = accelerator.prepare(model, vae, v3_model)

    #########################################################
    # 2. Grab checkpoints
    #########################################################
    # grab all the checkpoints
    # checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt") and "latest" not in f]
    # checkpoints.sort(key=lambda x: int(x.split(".")[0]))
    # if rank == 0:
    #     logger.info(f"Found {len(checkpoints)} checkpoints")
    # checkpoints = [f for f in checkpoints if int(f.split(".")[0]) % args.eval_every == 0]
    # checkpoints = [f for f in checkpoints if int(f.split(".")[0]) >= args.start_ep]
    # checkpoints = [f for f in checkpoints if int(f.split(".")[0]) <= args.end_ep]
    # if rank == 0:
    #     logger.info(f"Found {len(checkpoints)} checkpoints to evaluate")
    #     # log the checkpoints numbers
    #     for i, checkpoint in enumerate(checkpoints):
    #         logger.info(f"{checkpoint}")
    
    #     logger.info(f"----------Starting evaluation...----------")

    local_batch_size = args.global_batch_size // dist.get_world_size()
    iterations = args.sample_num // args.global_batch_size + 1
    print(local_batch_size, iterations)
    bs = local_batch_size
    n = torch.randn(len(plot_classes), args.in_channels, args.latent_size, args.latent_size, device="cuda")
    
    #########################################################
    # 3. Start evaluating
    #########################################################
    for repeat in range(args.repeats):
        seed = random.randint(0, 1000000)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.set_device(device)
        print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}, device={device}.")
        # for checkpoint in checkpoints:

        ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
        if args.disable_ema:
            model.load_state_dict(ckpt["model"], strict=False)
        else:
            model.load_state_dict(ckpt["ema"], strict=False)
        model.eval()
        del ckpt
        torch.cuda.empty_cache()

        if rank == 0 and args.wandb:
            wandb_log = {}

        # sample from the model
        for w in args.ws:
            if args.model_type == "meanflow":
                meanflow = MeanFlow(model,
                            image_size=args.latent_size,
                            in_channel=args.in_channels,
                            p_std=args.p_std,
                            p_mean=args.p_mean,
                            consistency_ratio=args.consistency_ratio,
                            jvp_api=args.jvp_api,
                            w=w,
                            p=args.p,
                            t_r_schedule=args.t_r_schedule)
            elif args.model_type == "sit":
                meanflow = Flow(model,
                            image_size=args.latent_size,
                            in_channel=args.in_channels,
                            p_std=args.p_std,
                            p_mean=args.p_mean,
                            consistency_ratio=args.consistency_ratio,
                            jvp_api=args.jvp_api,
                            w=w,
                            p=args.p,
                            t_r_schedule=args.t_r_schedule,
                            random_cfg=args.random_cfg)
                
            pred_list = []

            for i in (tqdm(range(iterations), desc=f"Evaluating checkpoint with w={w}") if rank == 0 else range(iterations)):
                # sample a class list of 1000 classes with bs
                class_idx = torch.randint(0, 1000, (bs,), device=device)
                if args.sample_method == "meanflow":
                    if args.two_step:
                        samples = meanflow.sample_two_step(model, class_idx=class_idx, w=w, device=device)
                    else:
                        samples = meanflow.sample_one_step(model, class_idx=class_idx, w=w, device=device)
                elif args.sample_method == "sit":
                    samples = meanflow.sample_sit_cfg(model, class_idx=class_idx, w=w, device=device)
                samples = vae.decode(samples / 0.18215).sample

                # rescale to 0-1
                samples = (samples + 1) / 2

                # Convert samples to numpy uint8 and save with Pillow
                samples_np = samples.clamp(0, 1).mul(255).to(torch.uint8).cpu().numpy()
                # samples_np shape: (bs, C, H, W) -> (bs, H, W, C) for Pillow
                samples_np = np.transpose(samples_np, (0, 2, 3, 1))
                from PIL import Image
                for idx, img_arr in enumerate(samples_np):
                    img = Image.fromarray(img_arr)
                    img.save(f"{eval_dir}/sample_repeat{repeat}_rank{rank}_w_{w}_idx_{idx}_iter{i}.png")

                #     pred = v3_model(samples)[0]
                #     if pred.size(2) != 1 or pred.size(3) != 1:
                #         pred = adaptive_avg_pool2d(pred, output_size=(1, 1))

                #     pred = pred.squeeze(3).squeeze(2).cpu()
                #     pred_list.append(pred)
                
                # # clear gpu cache
                # torch.cuda.empty_cache()
                # pred_list = torch.cat(pred_list, dim=0).to(device)

                # gathered = [torch.zeros_like(pred_list, device=device) for _ in range(dist.get_world_size())]
                # dist.all_gather(gathered, pred_list)
                # if rank == 0:
                #     pred_arr = torch.cat(gathered, dim=0).cpu().numpy()
                #     print(f"pred_arr shape: {pred_arr.shape}")
                #     mu = np.mean(pred_arr, axis=0)
                #     sigma = np.cov(pred_arr, rowvar=False)
                #     fid = calculate_frechet_distance(mu, sigma, real_mu, real_sigma)
                #     print(f"fid: {fid}")
                
                # # clean up cuda memory
                # torch.cuda.empty_cache()
                # dist.barrier()

                # # get the last 16 images
                # if rank == 0:
                #     if args.sample_method == "meanflow":
                #         if args.two_step:
                #             samples = meanflow.sample_two_step(model, class_idx=plot_classes, w=w, n=n, device=device)
                #         else:
                #             samples = meanflow.sample_one_step(model, class_idx=plot_classes, w=w, n=n, device=device)
                #     elif args.sample_method == "sit":
                #         samples = meanflow.sample_sit_cfg(model, class_idx=plot_classes, w=w, n=n, device=device)
                #     samples = vae.decode(samples / 0.18215).sample
                #     torchvision.utils.save_image(samples, f"{eval_dir}/epoch_{checkpoint.split('.')[0]}_w_{w}.png", nrow=4, normalize=True, value_range=(-1, 1))
                    
                #     if args.wandb:
                #         wandb_log[f"w_{w}_fid"] = fid
                #         wandb_log[f"w_{w}_samples"] = wandb.Image(f"{eval_dir}/epoch_{checkpoint.split('.')[0]}_w_{w}.png", caption=f"w_{w}_samples")
                #         wandb_log['epoch'] = int(checkpoint.split(".")[0])
                
                # # clean up cuda memory
                # torch.cuda.empty_cache()
                # dist.barrier()
        
            if rank == 0 and args.wandb:
                wandb_run.log(wandb_log)
    
    dist.barrier()
    if rank == 0:
        print("Done!")
        if args.wandb:
            wandb_run.finish()


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    # data and dir args
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--exp_name", type=str, default="test")
    parser.add_argument("--exp_group", type=str, default="meanflow_eval")
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--results_dir", type=str, default="results/256")
    parser.add_argument("--global_batch_size", type=int, default=256)
    parser.add_argument("--global_seed", type=int, default=0)
    parser.add_argument("--start_ep", type=int, default=10)
    parser.add_argument("--end_ep", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)

    # model args
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()) + list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--model_type", type=str, choices=["meanflow", "sit"], default="meanflow")
    parser.add_argument("--disable_ema", action="store_true")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--delta_t", action="store_true")
    parser.add_argument("--flip_t", action="store_true")

    # fid args
    parser.add_argument("--v3_dims", type=int, default=2048)
    parser.add_argument("--fid_stats_path", type=str, default="tools/stats/imagenet256_stats.npz")
    parser.add_argument("--sample_num", type=int, default=50000)

    # meanflow args
    parser.add_argument("--t_r_schedule", type=str, choices=["uniform", "linear", "cosine"], default="uniform")
    parser.add_argument("--p_std", type=float, default=0.1)
    parser.add_argument("--p_mean", type=float, default=-0.4)
    parser.add_argument("--consistency_ratio", type=float, default=0.25)
    parser.add_argument("--jvp_api", type=str, default="autograd")
    parser.add_argument("--p", type=float, default=2.0)
    parser.add_argument("--ws", type=float, nargs='+', default=[1.0])
    parser.add_argument("--sample_method", type=str, choices=["meanflow", "sit"], default="meanflow")
    parser.add_argument("--random_cfg", action="store_true")
    parser.add_argument("--two_step", action="store_true")

    args = parser.parse_args()
    with torch.no_grad():
        main(args)
