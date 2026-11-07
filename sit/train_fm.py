# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Version 2.0
# Train on VAE latent space
# more detail log in wandb
"""
A minimal training script for DiT.
"""
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.utils.data import Dataset, DataLoader
from collections import OrderedDict
import random
from copy import deepcopy
from time import time
import argparse
import json
import logging
import os
from accelerate import Accelerator
from flowmatching import Flow as MeanFlow
from models import DiT_models
from diffusers.models import AutoencoderKL
import torchvision
from sit_models import SiT_models
from tqdm import tqdm
import wandb
import numpy as np

#################################################################################
#                             Training Helper Functions                         #
#################################################################################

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
            # 50 % chance to flip the image
            if random.random() < 0.5:
                image_path = self.meta_data[idx]["latent"]
            else:
                image_path = self.meta_data[idx]["latent_flip"]

        image = torch.from_numpy(np.load(image_path)).squeeze(0)

        label = self.meta_data[idx]["label"]

        return image, label

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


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

#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    #########################################################
    # 0. Setup 
    #########################################################
    # set seed
    torch.manual_seed(args.global_seed)
    np.random.seed(args.global_seed)
    random.seed(args.global_seed)

    # Setup accelerator:
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    accelerator = Accelerator()
    device = accelerator.device

    # Setup an experiment folder:
    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_dir = f"{args.results_dir}/{args.exp_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        samples_dir = f"{experiment_dir}/samples"
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(samples_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
    
        # wandb
        if args.wandb:
            wandb_run = wandb.init(
                entity=os.environ.get("WANDB_ENTITY"),
                project="consistency training",
                name=args.exp_name,
                group=args.exp_group,
                config=vars(args),
            )

    #########################################################
    # 1. Create model
    #########################################################
    # 1.1. Load VAE
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    vae.eval()
    requires_grad(vae, False)

    # 1.2. Load DiT
    if args.model in DiT_models:
        model = DiT_models[args.model](
        input_size=args.latent_size,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        use_r=False
    )
    elif args.model in SiT_models:
        model = SiT_models[args.model](
            input_size=args.latent_size,
            num_classes=args.num_classes,
            learn_sigma=256,
            use_r=False,
        )
    
    # Note that parameter initialization is done within the DiT constructor
    model = model.to(device)
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    if accelerator.is_main_process:
        logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 1.3. Load pretrained SiT
    if args.distll:
        distll_model = SiT_models["SiT-XL/2"](
            input_size=args.latent_size,
            num_classes=1000,
            learn_sigma=256,
        )
        state_dict = torch.load(args.distll_ckpt, map_location="cpu", weights_only=False)
        distll_model.load_state_dict(state_dict)
        distll_model.eval()
        distll_model.to(device)
        requires_grad(distll_model, False)

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    # Resume training from a checkpoint if provided and exists
    if args.model_ckpt and os.path.exists(args.model_ckpt):
        checkpoint = torch.load(args.model_ckpt, map_location=torch.device(device), weights_only=False)
        init_epoch = checkpoint["epoch"] 
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        #opt.load_state_dict(checkpoint["opt"])
        train_steps = checkpoint["train_steps"]
        if accelerator.is_main_process:
            logger.info("=> loaded checkpoint (epoch {})".format(init_epoch))
        del checkpoint
    else:
        init_epoch = 0
        train_steps = 0
        # Ensure EMA is initialized with synced weights
        update_ema(ema, model, decay=0)

    #########################################################
    # 2. Load dataset
    #########################################################
    dataset = ImageNetDataset(args.data_path_sq if args.machine == "sq" else args.data_path_dm)
    loader = DataLoader(
        dataset,
        batch_size=int(args.global_batch_size // accelerator.num_processes),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path_sq if args.machine == 'sq' else args.data_path_dm})")
    
    #########################################################
    # 3. Prepare models for training
    #########################################################
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
    if args.distll:
        model, opt, loader, distll_model = accelerator.prepare(model, opt, loader, distll_model)
    else:
        model, opt, loader = accelerator.prepare(model, opt, loader)

    meanflow = MeanFlow(model,
                        distll_model=distll_model if args.distll else None,
                        self_distill=args.self_distill,
                        image_size=args.latent_size,
                        in_channel=args.in_channels,
                        p_std=args.p_std,
                        p_mean=args.p_mean,
                        consistency_ratio=args.consistency_ratio,
                        jvp_api=args.jvp_api,
                        w=args.w,
                        p=args.p,
                        pc=args.pc,
                        t_r_schedule=args.t_r_schedule)

    #########################################################
    # 4. Training loop
    #########################################################
    # Variables for monitoring/logging purposes:
    log_steps = 0
    running_loss = 0
    start_time = time()
    
    if accelerator.is_main_process:
        logger.info(f"Training for {args.epochs} epochs...")
        plot_classes = [471, 720, 114, 752, 523, 427, 937, 698]
        eval_noise = torch.randn(len(plot_classes), args.in_channels, args.latent_size, args.latent_size, device=device)

    for epoch in range(init_epoch, args.epochs+1):
        if accelerator.is_main_process:
            logger.info(f"Beginning epoch {epoch}...")
            #wandb_run.watch(model, log="all", log_freq=args.watch_every)
            grad_norms = []
            
        for x, y in tqdm(loader, total=len(loader)):
            x = x.to(device)
            y = y.to(device)

            loss = meanflow.loss(x, y)

            # manage grad and update model
            opt.zero_grad()
            accelerator.backward(loss)
            if accelerator.is_main_process:
                grad_norms.extend([p.grad.data.norm(2).unsqueeze(0) for p in model.parameters() if p.grad is not None])
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            update_ema(ema, model)

            # Log loss values:
            running_loss += loss.item()
            log_steps += 1
            train_steps += 1
            
            if train_steps % args.log_every == 0:
                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                avg_loss = avg_loss.item() / accelerator.num_processes
                if accelerator.is_main_process:
                    logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss:.8f}, Train Steps/Sec: {steps_per_sec:.2f}")
                    log_dict = {"train_loss": avg_loss, "steps": train_steps, "epoch": epoch}
                    grad_norms = torch.cat(grad_norms)
                    grad_norms = torch.nan_to_num(grad_norms,
                                                nan=torch.e ** (-18),
                                                posinf=torch.e ** (-16),
                                                neginf=torch.e ** (-14))
                    grad_norms_log = torch.log(grad_norms + torch.e ** (-20))
                    log_dict["grad_norms"] = wandb.Histogram(grad_norms.cpu().numpy())
                    log_dict["grad_norms_log"] = wandb.Histogram(grad_norms_log.cpu().numpy())
                    log_dict["Steps/sec"] = steps_per_sec
                    wandb_run.log(log_dict)
                    grad_norms = []

                # Reset monitoring variables:
                running_loss = 0
                log_steps = 0
                start_time = time()
            
            if accelerator.is_main_process and args.log_by_iteration:
                if train_steps % args.plot_every == 0:
                    # sample from train model and ema model
                    with torch.no_grad():
                        x_train = meanflow.sample(model, n=eval_noise, device=device)
                        x_ema = meanflow.sample(ema, n=eval_noise, device=device)
                        x = torch.cat([x_train, x_ema], dim=0)
                        # denormalize x to original range
                        #x = x * std + mean
                        samples = [vae.decode((x[i]/0.18215).unsqueeze(0)).sample for i in range(x.shape[0])]
                        samples = torch.cat(samples, dim=0)
                        torchvision.utils.save_image(samples, f"{samples_dir}/steps_{train_steps:07d}.png", nrow=4, normalize=True, value_range=(-1, 1))
                        wandb_run.log({"samples": wandb.Image(f"{samples_dir}/steps_{train_steps:07d}.png", caption="samples")})
                if train_steps % args.ckpt_every == 0:
                    checkpoint = {
                        "model": accelerator.unwrap_model(model).state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "epoch": epoch,
                        "train_steps": train_steps,
                        "args": args,
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")

            # Save DiT checkpoint:
        if accelerator.is_main_process:
            if epoch % args.plot_every == 0:
                # sample from train model and ema model
                with torch.no_grad():
                    x_train = meanflow.sample_sit_cfg(model, n=eval_noise, device=device)
                    x_ema = meanflow.sample_sit_cfg(ema, n=eval_noise, device=device)
                    x = torch.cat([x_train, x_ema], dim=0)
                    # denormalize x to original range
                    #x = x * std + mean
                    samples = [vae.decode((x[i]/0.18215).unsqueeze(0)).sample for i in range(x.shape[0])]
                    samples = torch.cat(samples, dim=0)
                    torchvision.utils.save_image(samples, f"{samples_dir}/epoch_{epoch:07d}.png", nrow=4, normalize=True, value_range=(-1, 1))
                    wandb_run.log({"samples": wandb.Image(f"{samples_dir}/epoch_{epoch:07d}.png", caption="samples")})
            if epoch % args.ckpt_every == 0:
                checkpoint = {
                    "model": accelerator.unwrap_model(model).state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "epoch": epoch,
                    "train_steps": train_steps,
                    "args": args,
                }
                checkpoint_path = f"{checkpoint_dir}/{epoch:07d}.pt"
                torch.save(checkpoint, checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")
            
    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...
    
    if accelerator.is_main_process:
        logger.info("Done!")


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    # data and dir args
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--data_path_sq", type=str, default="data/imagenet_256/vae_latents")
    parser.add_argument("--data_path_dm", type=str, default="data/imagenet_256/vae_latents")
    parser.add_argument("--machine", type=str, default="sq")
    parser.add_argument("--exp_name", type=str, default="test")
    parser.add_argument("--exp_group", type=str, default="meanflow")
    parser.add_argument("--results_dir", type=str, default="results/256")
    parser.add_argument("--resume_run", type=str, default=None)

    # model args
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()) + list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=1000)

    # meanflow args
    parser.add_argument("--t_r_schedule", type=str, choices=["uniform", "logit_normal"], default="logit_normal")
    parser.add_argument("--p_std", type=float, default=1.0)
    parser.add_argument("--p_mean", type=float, default=-0.4)
    parser.add_argument("--consistency_ratio", type=float, default=0.25)
    parser.add_argument("--jvp_api", type=str, default="autograd")
    parser.add_argument("--p", type=float, default=2.0)
    parser.add_argument("--pc", type=float, default=1e-3)
    parser.add_argument("--w", type=float, default=1.0)
    parser.add_argument("--distll_ckpt", type=str, default=None)
    parser.add_argument("--distll", action="store_true", help="Enable distillation if specified")
    parser.add_argument("--self_distill", action="store_true", help="Enable self distillation if specified")

    # optimization args
    parser.add_argument("--optimizer", type=str, choices=["adam", "adamw"], default="adam")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0)

    # training args
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global_batch_size", type=int, default=256)
    parser.add_argument("--global_seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--watch_every", type=int, default=5000)
    parser.add_argument("--plot_every", type=int, default=1)
    parser.add_argument("--ckpt_every", type=int, default=5)
    parser.add_argument("--log_by_iteration", action="store_true", help="Log by iteration instead of epoch if specified")
    parser.add_argument("--model_ckpt", type=str, default=None)
    parser.add_argument("--grad_clip", type=float, default=0.0)

    args = parser.parse_args()
    main(args)
