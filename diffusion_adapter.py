"""
Diffusion model over the space of bias adapters.

Treats the flattened bias vector as a 1D signal and trains a small denoising
diffusion model to generate new adapters or denoise an ensemble.

Two modes:
  1. train  – learn the distribution of bias adapters from N trained examples
  2. sample – generate a new adapter (optionally conditioned on a task embedding)
"""

import argparse
import json
import math
import os

import torch
import torch.nn as nn
from tqdm import tqdm


# ── Adapter <-> flat vector helpers ──────────────────────────────────────────


def adapters_to_matrix(adapters: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, dict]:
    """Stack N adapters into an (N, D) matrix and return a metadata dict for unflattening."""
    ref = adapters[0]
    keys = sorted(ref.keys())
    slices = {}
    offset = 0
    for k in keys:
        numel = ref[k].numel()
        slices[k] = (offset, offset + numel, list(ref[k].shape))
        offset += numel

    rows = []
    for adapter in adapters:
        flat = torch.cat([adapter[k].float().reshape(-1) for k in keys])
        rows.append(flat)

    return torch.stack(rows), {"keys": keys, "slices": slices, "dim": offset}


def vector_to_adapter(vec: torch.Tensor, meta: dict) -> dict[str, torch.Tensor]:
    adapter = {}
    for k in meta["keys"]:
        start, end, shape = meta["slices"][k]
        adapter[k] = vec[start:end].reshape(shape)
    return adapter


# ── Noise schedule ───────────────────────────────────────────────────────────


class CosineNoiseSchedule:
    def __init__(self, timesteps=1000, s=0.008):
        self.timesteps = timesteps
        steps = torch.arange(timesteps + 1, dtype=torch.float64)
        alpha_bar = torch.cos(((steps / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
        self.betas = betas.clamp(max=0.999).float()
        self.alphas = (1.0 - self.betas).float()
        self.alpha_bar = torch.cumprod(self.alphas, dim=0).float()

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        ab = self.alpha_bar[t].unsqueeze(-1).to(x0.device)
        return torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise, noise


# ── Denoising network ───────────────────────────────────────────────────────


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class BiasDenoiser(nn.Module):
    """MLP denoiser for 1D bias adapter vectors."""

    def __init__(self, adapter_dim, hidden_dim=1024, time_dim=256, cond_dim=0):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        input_dim = adapter_dim + hidden_dim + cond_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, adapter_dim),
        )

    def forward(self, x, t, cond=None):
        t_emb = self.time_mlp(t)
        inp = torch.cat([x, t_emb], dim=-1)
        if cond is not None:
            inp = torch.cat([inp, cond], dim=-1)
        return self.net(inp)


# ── Training ─────────────────────────────────────────────────────────────────


def augment_adapters(data: torch.Tensor, num_augmented: int, noise_std: float = 0.01):
    """Create synthetic adapter variations via interpolation + small noise."""
    n = data.shape[0]
    augmented = [data]
    for _ in range(num_augmented // n):
        idx_a = torch.randint(0, n, (n,))
        idx_b = torch.randint(0, n, (n,))
        lam = torch.rand(n, 1)
        interp = lam * data[idx_a] + (1 - lam) * data[idx_b]
        interp += torch.randn_like(interp) * noise_std
        augmented.append(interp)
    return torch.cat(augmented, dim=0)[:num_augmented + n]


def train_diffusion(
    adapter_dir: str,
    num_adapters: int,
    output_dir: str,
    timesteps: int = 1000,
    hidden_dim: int = 1024,
    lr: float = 1e-4,
    epochs: int = 500,
    augment_factor: int = 100,
    batch_size: int = 32,
    device: str = "cuda",
):
    from ensemble import load_adapters

    adapters = load_adapters(adapter_dir, num_adapters)
    data, meta = adapters_to_matrix(adapters)
    adapter_dim = meta["dim"]
    print(f"Adapter dim: {adapter_dim:,} parameters")

    data_mean = data.mean(dim=0)
    data_std = data.std(dim=0).clamp(min=1e-6)
    data_norm = (data - data_mean) / data_std

    data_aug = augment_adapters(data_norm, augment_factor * num_adapters)
    print(f"Training samples after augmentation: {data_aug.shape[0]}")

    schedule = CosineNoiseSchedule(timesteps)
    model = BiasDenoiser(adapter_dim, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Denoiser parameters: {n_params:,}")

    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(data_aug.shape[0])
        total_loss = 0
        n_batches = 0

        for i in range(0, data_aug.shape[0], batch_size):
            batch = data_aug[perm[i : i + batch_size]].to(device)
            t = torch.randint(0, timesteps, (batch.shape[0],))
            noisy, noise = schedule.q_sample(batch, t)
            noisy = noisy.to(device)
            noise = noise.to(device)
            t = t.to(device)

            pred = model(noisy, t)
            loss = nn.functional.mse_loss(pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % 50 == 0 or epoch == 0:
            avg = total_loss / n_batches
            print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg:.6f}")

    os.makedirs(output_dir, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "meta": meta,
        "data_mean": data_mean,
        "data_std": data_std,
        "timesteps": timesteps,
        "hidden_dim": hidden_dim,
        "adapter_dim": adapter_dim,
    }, os.path.join(output_dir, "diffusion_model.pt"))
    print(f"Diffusion model saved to {output_dir}")


# ── Sampling (DDPM) ─────────────────────────────────────────────────────────


@torch.no_grad()
def sample_adapter(
    diffusion_path: str,
    num_samples: int = 1,
    device: str = "cuda",
) -> list[dict[str, torch.Tensor]]:
    ckpt = torch.load(diffusion_path, map_location=device, weights_only=True)
    meta = ckpt["meta"]
    adapter_dim = ckpt["adapter_dim"]
    timesteps = ckpt["timesteps"]

    model = BiasDenoiser(adapter_dim, hidden_dim=ckpt["hidden_dim"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    schedule = CosineNoiseSchedule(timesteps)

    x = torch.randn(num_samples, adapter_dim, device=device)

    for t_val in tqdm(reversed(range(timesteps)), total=timesteps, desc="Sampling"):
        t = torch.full((num_samples,), t_val, device=device, dtype=torch.long)
        pred_noise = model(x, t)

        alpha = schedule.alphas[t_val]
        alpha_bar = schedule.alpha_bar[t_val]
        beta = schedule.betas[t_val]

        x = (1 / torch.sqrt(alpha)) * (
            x - (beta / torch.sqrt(1 - alpha_bar)) * pred_noise
        )

        if t_val > 0:
            noise = torch.randn_like(x)
            x += torch.sqrt(beta) * noise

    data_mean = ckpt["data_mean"].to(device)
    data_std = ckpt["data_std"].to(device)
    x = x * data_std + data_mean

    adapters = [vector_to_adapter(x[i].cpu(), meta) for i in range(num_samples)]
    return adapters


# ── Denoising an existing ensemble ───────────────────────────────────────────


@torch.no_grad()
def denoise_adapter(
    diffusion_path: str,
    adapter_path: str,
    noise_level: int = 100,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Start from an existing adapter (e.g. averaged ensemble), add noise, then denoise.

    This 'refines' the adapter by projecting it onto the learned manifold.
    """
    ckpt = torch.load(diffusion_path, map_location=device, weights_only=True)
    meta = ckpt["meta"]
    adapter_dim = ckpt["adapter_dim"]
    timesteps = ckpt["timesteps"]

    model = BiasDenoiser(adapter_dim, hidden_dim=ckpt["hidden_dim"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    schedule = CosineNoiseSchedule(timesteps)

    raw_adapter = torch.load(adapter_path, map_location="cpu", weights_only=True)
    keys = sorted(raw_adapter.keys())
    flat = torch.cat([raw_adapter[k].float().reshape(-1) for k in keys]).to(device)

    data_mean = ckpt["data_mean"].to(device)
    data_std = ckpt["data_std"].to(device)
    x_norm = (flat - data_mean) / data_std

    noise_level = min(noise_level, timesteps - 1)
    noise = torch.randn_like(x_norm)
    ab = schedule.alpha_bar[noise_level]
    x_noisy = torch.sqrt(ab) * x_norm + torch.sqrt(1 - ab) * noise
    x = x_noisy.unsqueeze(0)

    for t_val in tqdm(reversed(range(noise_level)), total=noise_level, desc="Denoising"):
        t = torch.full((1,), t_val, device=device, dtype=torch.long)
        pred_noise = model(x, t)

        alpha = schedule.alphas[t_val]
        alpha_bar_t = schedule.alpha_bar[t_val]
        beta = schedule.betas[t_val]

        x = (1 / torch.sqrt(alpha)) * (
            x - (beta / torch.sqrt(1 - alpha_bar_t)) * pred_noise
        )

        if t_val > 0:
            x += torch.sqrt(beta) * torch.randn_like(x)

    x = x.squeeze(0) * data_std + data_mean
    return vector_to_adapter(x.cpu(), meta)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")

    tr = sub.add_parser("train")
    tr.add_argument("--adapter_dir", type=str, default="outputs/bias_adapters")
    tr.add_argument("--num_adapters", type=int, default=5)
    tr.add_argument("--output_dir", type=str, default="outputs/diffusion")
    tr.add_argument("--epochs", type=int, default=500)
    tr.add_argument("--hidden_dim", type=int, default=1024)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--augment_factor", type=int, default=100)
    tr.add_argument("--batch_size", type=int, default=32)

    sa = sub.add_parser("sample")
    sa.add_argument("--diffusion_path", type=str,
                     default="outputs/diffusion/diffusion_model.pt")
    sa.add_argument("--num_samples", type=int, default=1)
    sa.add_argument("--output_dir", type=str, default="outputs/diffusion_sampled")

    dn = sub.add_parser("denoise")
    dn.add_argument("--diffusion_path", type=str,
                     default="outputs/diffusion/diffusion_model.pt")
    dn.add_argument("--adapter_path", type=str,
                     default="outputs/ensembled/ensemble_average.pt")
    dn.add_argument("--noise_level", type=int, default=100)
    dn.add_argument("--output_dir", type=str, default="outputs/diffusion_denoised")

    args = parser.parse_args()

    if args.command == "train":
        train_diffusion(
            adapter_dir=args.adapter_dir,
            num_adapters=args.num_adapters,
            output_dir=args.output_dir,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            augment_factor=args.augment_factor,
            batch_size=args.batch_size,
        )

    elif args.command == "sample":
        adapters = sample_adapter(args.diffusion_path, args.num_samples)
        os.makedirs(args.output_dir, exist_ok=True)
        for i, adapter in enumerate(adapters):
            path = os.path.join(args.output_dir, f"sampled_adapter_{i}.pt")
            torch.save(adapter, path)
            print(f"Saved sampled adapter to {path}")

    elif args.command == "denoise":
        adapter = denoise_adapter(
            args.diffusion_path, args.adapter_path, args.noise_level
        )
        os.makedirs(args.output_dir, exist_ok=True)
        path = os.path.join(args.output_dir, "denoised_adapter.pt")
        torch.save(adapter, path)
        print(f"Saved denoised adapter to {path}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
