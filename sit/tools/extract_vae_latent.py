import argparse
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from copy import deepcopy
from time import time
import argparse
import json
import numpy as np
import os
from torchvision import transforms
from tqdm import tqdm
from diffusers import AutoencoderKL
import matplotlib.pyplot as plt

class ImageNetDataset(Dataset):
    def __init__(self, data_path, transform=None):
        self.data_path = data_path
        
        json_path = os.path.join(data_path, "dataset.json")
        with open(json_path, "r") as f:
            self.meta_data = json.load(f)["labels"]
        
        self.transform = transform
    
    def __len__(self):
        return len(self.meta_data)
    
    def __getitem__(self, idx):
        image_path = os.path.join(self.data_path, self.meta_data[idx][0])
        image = Image.open(image_path).convert('RGB')

        if self.transform is not None:
            image = self.transform(image)

        label = self.meta_data[idx][1]

        return image, label, image_path
    
def denormalize(img_tensor, mean, std):
    """
    Undo normalization to get back to [0, 1] range for visualization.
    """
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    return img_tensor * std + mean

def show_tensor_image(image_tensor, mean=[0.5]*3, std=[0.5]*3):
    # Denormalize
    image_tensor = denormalize(image_tensor, mean, std)
    # Clip to [0, 1] to avoid out-of-bound values
    image_tensor = torch.clamp(image_tensor, 0, 1)
    # Convert to (H, W, C) for matplotlib
    image_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    # Plot
    plt.imshow(image_np)
    plt.axis('off')
    plt.savefig(f"test.png")
    plt.close()

def main(args):
    """
    Trains a new DiT model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # load vae
    device = args.device
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    vae.eval()

    # make output dir and flip dir 
    original_path = os.path.join(args.output_path, "original")
    flip_path = os.path.join(args.output_path, "flip")
    os.makedirs(original_path, exist_ok=True)
    os.makedirs(flip_path, exist_ok=True)

    json_dict = {"labels": []}

    # Setup data:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    dataset = ImageNetDataset(args.data_path, transform=transform)

    dataloader = DataLoader(dataset, batch_size=1,
        shuffle=False,
        drop_last=False)

    for image, label, image_path in tqdm(dataloader):
        image = image.to(device)
        image_flip = torch.flip(image, dims=[3]).to(device)

        # test
        # show_tensor_image(image.squeeze(0).cpu())
        # show_tensor_image(image_flip.squeeze(0).cpu())
        
        image_path = image_path[0]

        with torch.no_grad():
            latent = vae.encode(image).latent_dist.sample().mul_(0.18215)
            latent_flip = vae.encode(image_flip).latent_dist.sample().mul_(0.18215)

        # Handle both .png and .jpg extensions
        sub_path = os.path.join(image_path.split("/")[-2], image_path.split("/")[-1].replace(".png", ".npy").replace(".jpg", ".npy").replace(".jpeg", ".npy"))
        latent_path = os.path.join(original_path, sub_path)
        latent_flip_path = os.path.join(flip_path, sub_path)

        try:
            np.save(latent_path, latent.cpu().numpy())
        except Exception as e:
            os.makedirs(os.path.join(original_path, image_path.split("/")[-2]), exist_ok=True)
            np.save(latent_path, latent.cpu().numpy())
        try:
            np.save(latent_flip_path, latent_flip.cpu().numpy())
        except Exception as e:
            os.makedirs(os.path.join(flip_path, image_path.split("/")[-2]), exist_ok=True)
            np.save(latent_flip_path, latent_flip.cpu().numpy())

        json_dict["labels"].append({
            "latent": latent_path,
            "latent_flip": latent_flip_path,
            "label": int(label.cpu().numpy()),
        })
    
    with open(os.path.join(args.output_path, "dataset.json"), "w") as f:
        json.dump(json_dict, f)


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()

    # data and dir args
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data_path", type=str, default="data/imagenet_256/images")
    parser.add_argument("--vae", type=str, default="ema")
    parser.add_argument("--output_path", type=str, default="data/imagenet_256/vae_latents")

    args = parser.parse_args()
    
    with torch.no_grad():
        main(args)