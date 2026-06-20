# CLAUDE.md

Guidance for working in this repository.

## Python environment

- Use **`uv`** for all environment management.
- The local virtual environment lives in **`.venv/`** in the repository root (cwd).
- **Never** invoke the system `python`/`python3`. Run Python **only** inside the
  local `.venv` environment.

### Create / activate

```bash
uv venv .venv
source .venv/bin/activate
```

### Dependencies

The pinned `requirements.txt` is from 2022 and does not build against a modern
toolchain / recent torch (e.g. `albumentations==0.4.3` needs `pkg_resources` at
build time; `pytorch-lightning==1.4.2` is incompatible with torch 2.x). For
**inference** install only the runtime subset:

```bash
uv pip install omegaconf einops pillow opencv-python tqdm \
  "pytorch-lightning>=2.0" open-clip-torch transformers \
  invisible-watermark torch torchvision
```

For **GPU** install the CUDA torch build (machine has 2× RTX 3090, driver 580):

```bash
uv pip install --reinstall torch torchvision \
  --index-url https://download.pytorch.org/whl/cu124
```

One required source patch for PL 2.x — in `ldm/models/diffusion/ddpm.py`:
`from pytorch_lightning.utilities.distributed import rank_zero_only` →
`from pytorch_lightning.utilities.rank_zero import rank_zero_only`.

The script auto-selects CUDA when available (no flag); pick a GPU with
`CUDA_VISIBLE_DEVICES=0`.

## Project

This is **Stable Diffusion 2.0** (PyTorch). Inference scripts live in `scripts/`,
model/sampler code in `ldm/`.

### Checkpoints

- `checkpoints/sd2-1-base.ckpt` — SD 2.1-base in CompVis single-file format
  (~4.9 GB, eps / 512px). Converted locally from the diffusers model
  `Manojb/stable-diffusion-2-1-base` (already in the HF cache) because the
  official `stabilityai/stable-diffusion-2-base` repo is gated. Use it with
  `configs/stable-diffusion/v2-inference.yaml`.
- The text encoder **OpenCLIP ViT-H-14 (laion2b)** is fetched automatically by
  `open_clip` on first run (~3.9 GB) — its weights are then overridden by the
  ckpt's `cond_stage_model.*`.

Example run (per-step latent logging enabled):

```bash
source .venv/bin/activate
PYTHONPATH=. python scripts/txt2img.py \
    --prompt "a professional photograph of an astronaut riding a horse" \
    --ckpt checkpoints/sd2-1-base.ckpt \
    --config configs/stable-diffusion/v2-inference.yaml \
    --H 512 --W 512 --n_samples 1 --n_iter 1 --steps 50 \
    --latent_log_dir img_log
```

### Per-step latent logging

`scripts/txt2img.py` supports `--latent_log_dir <base>`: during the reverse
diffusion process it saves, for every step, the clean predicted latent
(`pred_x0`) and the renoised latent (`x_prev`) into `<base>/src/<prompt-hash>/`
(2 `.pt` files per step → 100 files for 50 steps), alongside a `prompt.txt`. If
the flag is unset, logging is skipped. Implemented via
`ldm/models/diffusion/latent_logger.py` and wired through the DDIM and PLMS
samplers (DPM sampler is not supported).

To turn the saved latents back into images, `scripts/decode_latents.py <base>`
decodes `<base>/src/<hash>/*.pt` through the model's VAE into
`<base>/img/<hash>/*.png` (copying `prompt.txt` across so both sides carry it):

```bash
PYTHONPATH=. python scripts/decode_latents.py img_log
```
