"""Decode saved latent `.pt` files back into PNG images.

Given the base log directory used by `--latent_log_dir` in `txt2img.py`, this
reads the latents from `<base>/src/<prompt-hash>/` and writes the decoded PNGs to
a mirrored `<base>/img/<prompt-hash>/`. Every `*.pt` latent is decoded through the
model's VAE decoder; any non-`.pt` files (e.g. `prompt.txt`) are copied across
unchanged so both `src/` and `img/` carry the prompt.

Usage:
    PYTHONPATH=. python scripts/decode_latents.py img_log \
        --ckpt checkpoints/sd2-1-base.ckpt \
        --config configs/stable-diffusion/v2-inference.yaml

You may also override the source/target sub-dirs explicitly with --src/--img.
"""

import argparse
import os
import shutil

import torch
import numpy as np
from PIL import Image
from einops import rearrange
from omegaconf import OmegaConf

from ldm.util import instantiate_from_config

torch.set_grad_enabled(False)


def load_model_from_config(config, ckpt, device):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    sd = pl_sd["state_dict"] if "state_dict" in pl_sd else pl_sd
    model = instantiate_from_config(config.model)
    model.load_state_dict(sd, strict=False)
    model.to(device)
    model.eval()
    return model


def latent_to_images(model, latent, device):
    """Decode a latent tensor [B,C,H,W] -> list of uint8 HWC numpy images."""
    latent = latent.to(device).float()
    if latent.dim() == 3:  # [C,H,W] -> add batch dim
        latent = latent.unsqueeze(0)
    x = model.decode_first_stage(latent)
    x = torch.clamp((x + 1.0) / 2.0, min=0.0, max=1.0)
    imgs = []
    for sample in x:
        arr = 255.0 * rearrange(sample.cpu().numpy(), "c h w -> h w c")
        imgs.append(arr.astype(np.uint8))
    return imgs


def parse_args():
    parser = argparse.ArgumentParser(description="Decode saved latent .pt files into PNG images.")
    parser.add_argument("base_dir", type=str,
                        help="base log dir; latents are read from <base>/src and PNGs written to <base>/img")
    parser.add_argument("--src", type=str, default="src",
                        help="name of the latents sub-dir under base_dir (default: src)")
    parser.add_argument("--img", type=str, default="img",
                        help="name of the images sub-dir under base_dir (default: img)")
    parser.add_argument("--ckpt", type=str, default="checkpoints/sd2-1-base.ckpt",
                        help="path to model checkpoint (its VAE is used for decoding)")
    parser.add_argument("--config", type=str, default="configs/stable-diffusion/v2-inference.yaml",
                        help="path to the model config")
    return parser.parse_args()


def main():
    opt = parse_args()
    input_dir = os.path.join(opt.base_dir, opt.src)
    output_dir = os.path.join(opt.base_dir, opt.img)
    if not os.path.isdir(input_dir):
        raise SystemExit(f"No latents directory found at {input_dir}")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    config = OmegaConf.load(opt.config)
    model = load_model_from_config(config, opt.ckpt, device)

    n_decoded, n_copied = 0, 0
    for root, _, files in os.walk(input_dir):
        rel = os.path.relpath(root, input_dir)
        out_root = os.path.join(output_dir, rel) if rel != "." else output_dir
        os.makedirs(out_root, exist_ok=True)

        for name in sorted(files):
            src = os.path.join(root, name)
            if name.endswith(".pt"):
                latent = torch.load(src, map_location="cpu")
                imgs = latent_to_images(model, latent, device)
                stem = os.path.splitext(name)[0]
                for i, arr in enumerate(imgs):
                    suffix = "" if len(imgs) == 1 else f"_{i:02d}"
                    out_path = os.path.join(out_root, f"{stem}{suffix}.png")
                    Image.fromarray(arr).save(out_path)
                    n_decoded += 1
            else:
                shutil.copy2(src, os.path.join(out_root, name))
                n_copied += 1

    print(f"Done: decoded {n_decoded} latent(s) to PNG, copied {n_copied} other file(s) -> {output_dir}")


if __name__ == "__main__":
    main()
