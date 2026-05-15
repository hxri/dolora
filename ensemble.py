"""Ensemble multiple bias adapters via different strategies."""

import argparse
import os

import torch


def load_adapters(adapter_dir: str, num_adapters: int) -> list[dict[str, torch.Tensor]]:
    adapters = []
    for i in range(num_adapters):
        path = os.path.join(adapter_dir, f"adapter_{i}", "bias_adapter.pt")
        adapters.append(torch.load(path, map_location="cpu", weights_only=True))
    return adapters


def ensemble_average(adapters: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    merged = {}
    keys = adapters[0].keys()
    for key in keys:
        stacked = torch.stack([a[key].float() for a in adapters])
        merged[key] = stacked.mean(dim=0)
    return merged


def ensemble_median(adapters: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    merged = {}
    for key in adapters[0].keys():
        stacked = torch.stack([a[key].float() for a in adapters])
        merged[key] = stacked.median(dim=0).values
    return merged


def ensemble_trim_mean(
    adapters: list[dict[str, torch.Tensor]], trim_frac: float = 0.2
) -> dict[str, torch.Tensor]:
    """Average after dropping the top/bottom trim_frac of values per element."""
    merged = {}
    n = len(adapters)
    k = max(1, int(n * trim_frac))
    for key in adapters[0].keys():
        stacked = torch.stack([a[key].float() for a in adapters])
        sorted_vals, _ = stacked.sort(dim=0)
        trimmed = sorted_vals[k : n - k]
        merged[key] = trimmed.mean(dim=0)
    return merged


STRATEGIES = {
    "average": ensemble_average,
    "median": ensemble_median,
    "trim_mean": ensemble_trim_mean,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_dir", type=str, default="outputs/bias_adapters")
    parser.add_argument("--num_adapters", type=int, default=5)
    parser.add_argument("--strategy", type=str, default="average", choices=STRATEGIES.keys())
    parser.add_argument("--output_dir", type=str, default="outputs/ensembled")
    args = parser.parse_args()

    print(f"Loading {args.num_adapters} adapters from {args.adapter_dir}...")
    adapters = load_adapters(args.adapter_dir, args.num_adapters)

    print(f"Ensembling with strategy: {args.strategy}")
    merged = STRATEGIES[args.strategy](adapters)

    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, f"ensemble_{args.strategy}.pt")
    torch.save(merged, save_path)

    total_params = sum(v.numel() for v in merged.values())
    size_kb = sum(v.nbytes for v in merged.values()) / 1024
    print(f"Ensembled adapter: {total_params:,} params, {size_kb:.1f} KB")
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()
