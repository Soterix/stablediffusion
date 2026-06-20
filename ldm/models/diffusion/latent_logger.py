"""Per-step latent logging for the reverse diffusion process.

For every step of the reverse process the sampler produces two latents:
  * ``pred_x0`` -- the clean predicted latent (the model's current estimate of x_0);
  * ``x_prev``  -- the renoised ("noised back") latent fed into the next step.

This helper persists both for every step into ``<base>/src/<prompt-hash>/`` so
that a 50-step run yields 100 ``.pt`` files (2 per step) plus a ``prompt.txt``.
Decoded PNGs (see ``scripts/decode_latents.py``) mirror this under
``<base>/img/<prompt-hash>/``. If no base directory is given the logger is simply
never constructed and logging is skipped.
"""

import os
import hashlib

import torch


def _unique_dir(base):
    """Return ``base`` if free, otherwise ``base_1``, ``base_2``, ... .

    Keeps separate sampler runs of the same prompt (e.g. ``--n_iter > 1``) from
    overwriting each other, while the very first run lands in the clean hash dir.
    """
    if not os.path.exists(base) or not os.listdir(base):
        return base
    i = 1
    while os.path.exists(f"{base}_{i}") and os.listdir(f"{base}_{i}"):
        i += 1
    return f"{base}_{i}"


class LatentLogger:
    """Saves the (pred_x0, x_prev) latent pair for every reverse-diffusion step."""

    def __init__(self, base_dir, prompt):
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        # latents live under <base>/src/<hash>/ ; decoded images go to <base>/img/<hash>/
        self.out_dir = _unique_dir(os.path.join(base_dir, "src", prompt_hash))
        os.makedirs(self.out_dir, exist_ok=True)
        # store the prompt itself so the hashed folder stays human-readable
        with open(os.path.join(self.out_dir, "prompt.txt"), "w") as f:
            f.write(prompt)
        print(f"Logging per-step latents to {self.out_dir}")

    def log(self, step, pred_x0, x_prev):
        """Write the clean and renoised latent for a single reverse step."""
        torch.save(pred_x0.detach().float().cpu(),
                   os.path.join(self.out_dir, f"step_{step:03d}_pred_x0.pt"))
        torch.save(x_prev.detach().float().cpu(),
                   os.path.join(self.out_dir, f"step_{step:03d}_x_prev.pt"))
