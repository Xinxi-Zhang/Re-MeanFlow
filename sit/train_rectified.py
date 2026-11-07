#################################################################################
#                             Import Packages                             #
#################################################################################
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.utils.data import Dataset, DataLoader
from collections import OrderedDict
import random
from copy import deepcopy
import argparse
import json
import logging
import os, time
from accelerate import Accelerator
from meanflow import MeanFlow
from diffusers.models import AutoencoderKL
import torchvision
from sit_models import SiT_models
from tqdm import tqdm
import wandb
import numpy as np
from tools.running_logger import RunningLogger
from pytorch_fid.inception import InceptionV3
from torch.nn.functional import adaptive_avg_pool2d
from pytorch_fid.fid_score import calculate_frechet_distance

#################################################################################
#                             Training Helper Functions                         #
#################################################################################
class ImageNetDataset_new(Dataset):
    def __init__(self, json_path, mode=1, reverse=False):
        with open(json_path, "r") as f:
            data = json.load(f)
        
        self.root = data["root"].replace("real_imagenet_256", "imagenet_256")
        self.latent_path = data["latent_path"]
        self.noise_path = data["noise_path"]
        self.label = data["label"]
        self.type = data["type"]

        if mode == 1:
            indices = [i for i, t in enumerate(self.type) if t in [0, 1]]
            self.latent_path = [self.latent_path[i] for i in indices]
            self.noise_path = [self.noise_path[i] for i in indices]
            self.label = [self.label[i] for i in indices]
            self.type = [self.type[i] for i in indices]
            self.mode = 1
        elif mode == 2:
            #randomly pick 3 million images that type is not in [0, 1]
            indices = [i for i, t in enumerate(self.type) if t not in [0, 1]]
            #indices = np.random.choice(indices, 6000000, replace=False)
            self.latent_path = [self.latent_path[i] for i in indices]
            self.noise_path = [self.noise_path[i] for i in indices]
            self.label = [self.label[i] for i in indices]
            self.type = [self.type[i] for i in indices]
            self.mode = 2
        else:
            self.mode = 0

        if reverse:
            self.label = self.label[::-1]
            self.latent_path = self.latent_path[::-1]
            self.noise_path = self.noise_path[::-1]
            self.type = self.type[::-1]
    
    def __len__(self):
        return len(self.label)
    
    def __getitem__(self, idx):
        while True:
            try:
                image_path = os.path.join(self.root, self.latent_path[idx])
                noise_path = os.path.join(self.root, self.noise_path[idx])
                label = self.label[idx]
                type_ = self.type[idx]

                image = torch.from_numpy(np.load(image_path)).squeeze(0)
                noise = torch.from_numpy(np.load(noise_path)).squeeze(0)
                label = self.label[idx]

                break
            except:
                # Randomly select a new index
                if self.mode == 1:
                    raise FileNotFoundError(f"Error loading image: {image_path}")
                #print(f"Error loading image: {image_path}")
                idx = random.randint(0, len(self.label) - 1)

        return image, noise, label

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

def check_grad(module):
    for name, param in module.named_parameters():
        if param.requires_grad:
            print(f"{name} has grad")
            if param.grad is not None:
                flat_grad = param.grad.flatten()
                grad_mean = flat_grad.mean().item()
                grad_var = flat_grad.var().item()
                print(f"    mean: {grad_mean:.6f}, var: {grad_var:.6f}")
            else:
                print("    no grad computed yet")
        else:
            print(f"{name} has no grad")

#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    #########################################################
    # 0. Setup 
    #########################################################
    # Setup accelerator:
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps)
    device = accelerator.device

    # set seed
    rank = device.index if device.index is not None else 0
    torch.manual_seed(args.global_seed + rank)
    np.random.seed(args.global_seed + rank)
    random.seed(args.global_seed + rank)

    # Setup an experiment folder and wandb:
    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_dir = f"{args.results_dir}/{args.exp_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        samples_dir = f"{experiment_dir}/samples"
        eval_dir = f"{experiment_dir}/eval"
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(samples_dir, exist_ok=True)
        os.makedirs(eval_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
    
        # wandb
        if args.wandb:
            wandb_run = wandb.init(
                entity=os.environ.get("WANDB_ENTITY"),
                project="Re-MeanFlow",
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

    #TODO debug
    args.delta_t = True
    args.flip_t = True
    model = SiT_models[args.model](
            input_size=args.latent_size,
            num_classes=args.num_classes,
            learn_sigma=256,
            use_r=True,
            delta_t=args.delta_t,
            flip=args.flip_t
        )
    
    # Note that parameter initialization is done within the DiT constructor
    checkpoint = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint, strict=False)
    model = model.to(device)
    del checkpoint

    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    if accelerator.is_main_process:
        logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    param_list = list(model.parameters())
        
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(param_list, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adam":
        opt = torch.optim.Adam(param_list, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    # Resume training from a checkpoint if provided and exists
    if args.model_ckpt and os.path.exists(args.model_ckpt):
        checkpoint = torch.load(args.model_ckpt, map_location=torch.device(device), weights_only=False)
        init_epoch = checkpoint["epoch"] 
        if args.resume_ema:
            model.load_state_dict(checkpoint["ema"])
        else:
            model.load_state_dict(checkpoint["model"])
            if not args.no_resume_opt:
                opt.load_state_dict(checkpoint["opt"])
        ema.load_state_dict(checkpoint["ema"])

        train_steps = checkpoint["train_steps"]
        if accelerator.is_main_process:
            logger.info("=> loaded checkpoint (epoch {})".format(init_epoch))
        del checkpoint
        torch.cuda.empty_cache()
    else:
        init_epoch = 0
        train_steps = 0
        # Ensure EMA is initialized with synced weights
        if args.init_ckpt is not None:
            update_ema(ema, model, decay=0)

    #########################################################
    # 2. Load dataset                   
    #########################################################
    dataset = ImageNetDataset_new(args.data_json, args.mode, args.reverse)
    loader = DataLoader(
        dataset,
        batch_size=int(args.global_batch_size // accelerator.num_processes),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(dataset):,} images")
    
    #########################################################
    # 3. Prepare models for training
    #########################################################
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
    model, opt, loader = accelerator.prepare(model, opt, loader)

    meanflow = MeanFlow(model,
                        image_size=args.latent_size,
                        in_channel=args.in_channels,
                        p_std=args.p_std,
                        p_mean=args.p_mean,
                        consistency_ratio=args.consistency_ratio,
                        jvp_api=args.jvp_api,
                        w=args.w,
                        w_pi=args.w_pi,
                        p=args.p,
                        pc=args.pc,
                        t_r_schedule=args.t_r_schedule)

    #########################################################
    # 4. Training loop
    #########################################################
    eval_classes = [471, 720, 114, 752, 523, 427, 937, 698]
    sample_num = 50000
    fid_stats = np.load(args.fid_stats_path)
    real_mu = fid_stats['mu']
    real_sigma = fid_stats['sigma']
    
    def eval_fid(eval_bs):
        torch.cuda.empty_cache()
        ema.eval()
        block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[args.v3_dims]
        v3_model = InceptionV3([block_idx]).to(device)
        v3_model.eval()
        iterations = sample_num // (eval_bs * accelerator.num_processes) + 1

        if accelerator.is_main_process:
            logger.info(f"Evaluating FID...")
        
        print(f"rank: {rank}, iterations: {iterations}, bs: {eval_bs}, sample_num: {sample_num}")

        pred_list = []
        for i in (tqdm(range(iterations), desc=f"Evaluating FID") if rank == 0 else range(iterations)):
            # sample a class list of 1000 classes with bs
            class_idx = torch.randint(0, 1000, (eval_bs,), device=device)
            if args.RE:
                samples = meanflow.sample_one_step_RE(ema, class_idx=class_idx, device=device)
            else:   
                samples = meanflow.sample_one_step(ema, class_idx=class_idx, device=device)
            samples = vae.decode(samples / 0.18215).sample

            # rescale to 0-1
            samples = (samples + 1) / 2

            pred = v3_model(samples)[0]
            if pred.size(2) != 1 or pred.size(3) != 1:
                pred = adaptive_avg_pool2d(pred, output_size=(1, 1))

            pred = pred.squeeze(3).squeeze(2).cpu()
            pred_list.append(pred)
                
        # clear gpu cache
        torch.cuda.empty_cache()
        pred_list = torch.cat(pred_list, dim=0).to(device)

        gathered = accelerator.gather(pred_list)
        if accelerator.is_main_process:
            pred_arr = gathered.cpu().numpy()
            print(f"pred_arr shape: {pred_arr.shape}")
            mu = np.mean(pred_arr, axis=0)
            sigma = np.cov(pred_arr, rowvar=False)
            fid = calculate_frechet_distance(mu, sigma, real_mu, real_sigma)
            print(f"fid: {fid}")

            # save some samples
            samples = meanflow.sample_one_step(ema, class_idx=eval_classes, device=device)
            samples = vae.decode(samples / 0.18215).sample
            torchvision.utils.save_image(samples, f"{eval_dir}/{train_steps:07d}.png", nrow=4, normalize=True, value_range=(-1, 1))
            if args.wandb:
                wandb_run.log({"fid_images": wandb.Image(f"{eval_dir}/{train_steps:07d}.png", caption="fid_samples"),
                               "fid": fid})
            
            del pred_arr, mu, sigma, fid
        
        del v3_model, pred_list, gathered
        torch.cuda.empty_cache()

    if accelerator.is_main_process:
        running_logger = RunningLogger()
        logger.info(f"Training for {args.epochs} epochs...")
        plot_classes = [471, 720, 114, 752, 523, 427, 937, 698]
        eval_noise = torch.randn(len(plot_classes), args.in_channels, args.latent_size, args.latent_size, device=device)        
        if args.init_ckpt or args.model_ckpt:
            with torch.no_grad():
                x = meanflow.sample_one_step(ema, n=eval_noise, device=device)
                samples = [vae.decode((x[i]/0.18215).unsqueeze(0)).sample for i in range(x.shape[0])]
                samples = torch.cat(samples, dim=0)
                torchvision.utils.save_image(samples, f"{samples_dir}/init.png", nrow=4, normalize=True, value_range=(-1, 1))
                if args.wandb:
                    wandb_run.log({"samples": wandb.Image(f"{samples_dir}/init.png", caption="samples")})

    try:
        count_clip = 0
        count_original = 0
        count = 0
        for epoch in range(init_epoch, args.epochs+1):
            if accelerator.is_main_process:
                logger.info(f"Beginning epoch {epoch}...")
            
            accelerator.wait_for_everyone()
            torch.cuda.empty_cache()
                
            for x, n, y in tqdm(loader, total=len(loader)):

                model.train()
                with accelerator.accumulate(model):
                    # count += 1
                    # if count < 100000:
                    #     continue
                    x = x.to(device)
                    n = n.to(device)
                    y = y.to(device)

                    n = torch.randn_like(n, device=device) #TODO ablation

                    meanflow.w_pi = 1 + (args.w_pi-1) * torch.rand(1, device=device).item()  # Random value between 1 and 3
                    meanflow.w = max(1.0, meanflow.w_pi-1)

                    if args.distance_clip > 0:
                        dis = torch.mean((n-x)**2, dim=(1, 2, 3))
                        original_bs = x.shape[0]
                        mask = dis < args.distance_clip
                        if sum(mask) == 0:
                            continue
                        x = x[mask]
                        n = n[mask]
                        y = y[mask]

                        if accelerator.is_main_process:
                            count_clip += sum(mask)
                            count_original += original_bs
                            if train_steps % 100 == 0:
                                logger.info(f"distance_clip_num: {count_clip}, original_bs: {count_original}, percentage: {count_clip / count_original * 100:.2f}%")

                    # 1. noise augmentation
                    # if args.noise_ratio == -1:
                    #     # Sample random noise ratios between 0 and 1 for each instance in batch
                    #     batch_noise_ratios = torch.rand(n.shape[0], 1, 1, 1, device=device) * 0.1
                    #     random_noise = torch.randn_like(n, device=device)
                    #     n = n * torch.sqrt(1 - batch_noise_ratios) + random_noise * torch.sqrt(batch_noise_ratios)
                    # elif args.noise_ratio == -2:
                    #     batch_noise_ratios = torch.rand(n.shape[0], 1, 1, 1, device=device)
                    #     random_noise = torch.randn_like(n, device=device)
                    #     n = n * torch.sqrt(1 - batch_noise_ratios) + random_noise * torch.sqrt(batch_noise_ratios)
                    # elif args.noise_ratio > 0:
                    #     batch_noise_ratios = torch.ones(n.shape[0], 1, 1, 1, device=device) * args.noise_ratio
                    #     random_noise = torch.randn_like(n, device=device)
                    #     n = n * torch.sqrt(1 - batch_noise_ratios) + random_noise * torch.sqrt(batch_noise_ratios)

                    # 2. loss   
                    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
                        loss_dict = meanflow.loss(x, y, noise=n)

                    # manage grad and update model
                    opt.zero_grad()
                    accelerator.backward(loss_dict["loss"])
                    
                    if accelerator.is_main_process:
                        running_logger.grad_norms.extend([p.grad.data.norm(2).unsqueeze(0) for p in model.parameters() if p.grad is not None])

                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
                    train_steps += 1
                
                if accelerator.sync_gradients:
                    update_ema(ema, model, decay=args.ema_rate)

                if train_steps % args.eval_every == 0:
                    accelerator.wait_for_everyone()
                    with torch.no_grad():
                        eval_fid(x.shape[0])

                # Log loss values:
                if accelerator.is_main_process:
                    running_logger.log_loss(loss_dict)
                    running_logger.train_steps = train_steps
                
                    if running_logger.log_steps % args.log_every == 0:
                        log_dict = {"steps": train_steps, "epoch": epoch, "w_pi": meanflow.w_pi}
                        log_dict = running_logger.log(logger, log_dict)

                        if args.wandb:
                            wandb_run.log(log_dict)
                        
                        running_logger.reset()
                
                if accelerator.is_main_process and args.log_by_iteration:
                    if train_steps % args.plot_every == 0:
                        # sample from train model and ema model
                        with torch.no_grad():
                            model.eval()
                            ema.eval()
                            x_train = meanflow.sample_one_step(model, n=eval_noise, device=device)
                            x_ema = meanflow.sample_one_step(ema, n=eval_noise, device=device)
                            x = torch.cat([x_train, x_ema], dim=0)
                            # denormalize x to original range
                            #x = x * std + mean
                            samples = [vae.decode((x[i]/0.18215).unsqueeze(0)).sample for i in range(x.shape[0])]
                            samples = torch.cat(samples, dim=0)
                            torchvision.utils.save_image(samples, f"{samples_dir}/steps_{train_steps:07d}.png", nrow=4, normalize=True, value_range=(-1, 1))
                            if args.wandb:
                                wandb_run.log({"samples": wandb.Image(f"{samples_dir}/steps_{train_steps:07d}.png", caption="samples"), "steps": train_steps})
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
                    if train_steps % args.save_latest == 0:
                        checkpoint = {
                            "model": accelerator.unwrap_model(model).state_dict(),
                            "ema": ema.state_dict(),
                            "opt": opt.state_dict(),
                            "epoch": epoch,
                            "train_steps": train_steps,
                            "args": args,
                        }
                        checkpoint_path = f"{checkpoint_dir}/latest.pt"
                        torch.save(checkpoint, checkpoint_path)
                        logger.info(f"Saved checkpoint to {checkpoint_path}")
    except Exception as e:
        # save latest checkpoint
        if accelerator.is_main_process:
            checkpoint = {
                "model": accelerator.unwrap_model(model).state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "epoch": epoch,
                "train_steps": train_steps,
                "args": args,
            }
            checkpoint_path = f"{checkpoint_dir}/latest.pt"
            torch.save(checkpoint, checkpoint_path)
        else:
            # sleep for 1 min
            time.sleep(60)
        logging.getLogger(__name__).error(f"Error in training loop: {e}")
        raise e
            
    model.eval() 
    ema.eval()
    
    if accelerator.is_main_process:
        logger.info("Done!")
        if args.wandb:
            wandb_run.finish()
        accelerator.end_training()


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    # data and dir args
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--data_json", type=str, default="data/dataset_256.json")
    parser.add_argument("--exp_name", type=str, default="test")
    parser.add_argument("--exp_group", type=str, default="meanflow")
    parser.add_argument("--results_dir", type=str, default="results/256")
    parser.add_argument("--model_type", type=str, default=None)

    # model args
    parser.add_argument("--model", type=str, default="SiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--latent_size", type=int, default=32)
    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--init_ckpt", type=str, default="pretrained_models/SiT-XL-2-256x256.pt")
    parser.add_argument("--delta_t", action="store_true")
    parser.add_argument("--flip_t", action="store_true")
    parser.add_argument("--ema_rate", type=float, default=0.9999)

    # meanflow args
    parser.add_argument("--t_r_schedule", type=str, choices=["uniform", "logit_normal", "re2_truncate"], default="logit_normal")
    parser.add_argument("--p_std", type=float, default=1.0)
    parser.add_argument("--p_mean", type=float, default=-0.4)
    parser.add_argument("--consistency_ratio", type=float, default=0.25)
    parser.add_argument("--jvp_api", type=str, default="autograd")
    parser.add_argument("--p", type=float, default=2.0)
    parser.add_argument("--pc", type=float, default=1e-3)
    parser.add_argument("--w", type=float, default=1.0)
    parser.add_argument("--w_pi", type=float, default=1.0)
    parser.add_argument("--noise_ratio", type=float, default=-1.0)
    parser.add_argument("--distll", action="store_true", help="Enable distillation if specified")

    # optimization args
    parser.add_argument("--optimizer", type=str, choices=["adam", "adamw"], default="adam")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--no_resume_opt", action="store_true")

    # training args
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global_batch_size", type=int, default=4)
    parser.add_argument("--global_seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--watch_every", type=int, default=1000)
    parser.add_argument("--plot_every", type=int, default=1)
    parser.add_argument("--ckpt_every", type=int, default=5)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--log_by_iteration", action="store_true", help="Log by iteration instead of epoch if specified")
    parser.add_argument("--model_ckpt", type=str, default=None)
    parser.add_argument("--resume_ema", action="store_true")
    parser.add_argument("--grad_clip", type=float, default=0.0)
    parser.add_argument("--save_latest", type=int, default=1000)
    parser.add_argument("--RE", action="store_true")
    parser.add_argument("--mode", type=int, default=1)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--distance_clip", type=float, default=0.0)

    parser.add_argument("--fid_stats_path", type=str, default="tools/stats/imagenet256_stats.npz")
    parser.add_argument("--v3_dims", type=int, default=2048)

    args = parser.parse_args()
    main(args)