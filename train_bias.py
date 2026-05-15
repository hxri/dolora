"""Train multiple bias-only adapters on a quantized Qwen3-4B."""

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import default_data_collator, get_linear_schedule_with_warmup

from config import BiasTrainConfig, ModelConfig
from data_utils import get_shard, get_training_data
from model_utils import extract_bias_adapter, freeze_all_except_bias, get_quantized_model


def train_one_adapter(model, train_dataset, cfg: BiasTrainConfig, adapter_idx: int):
    shard = get_shard(train_dataset, adapter_idx, cfg.num_adapters, seed=cfg.seed_base)
    print(f"\n--- Adapter {adapter_idx} | {len(shard)} training examples ---")

    loader = DataLoader(
        shard,
        batch_size=cfg.per_device_batch_size,
        shuffle=True,
        collate_fn=default_data_collator,
    )

    bias_params = [p for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(bias_params, lr=cfg.learning_rate)
    total_steps = len(loader) * cfg.num_epochs // cfg.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * cfg.warmup_ratio),
        num_training_steps=total_steps,
    )

    model.train()
    for epoch in range(cfg.num_epochs):
        total_loss = 0
        optimizer.zero_grad()
        pbar = tqdm(loader, desc=f"Adapter {adapter_idx} Epoch {epoch}")
        for step, batch in enumerate(pbar):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / cfg.gradient_accumulation_steps
            loss.backward()
            total_loss += loss.item()

            if (step + 1) % cfg.gradient_accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                pbar.set_postfix(loss=f"{total_loss:.4f}")
                total_loss = 0

    adapter = extract_bias_adapter(model)

    save_dir = os.path.join(cfg.output_dir, f"adapter_{adapter_idx}")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(adapter, os.path.join(save_dir, "bias_adapter.pt"))
    print(f"Saved adapter {adapter_idx} to {save_dir}")

    return adapter


def save_base_biases(model, output_dir):
    """Save the original biases before training so we can reset between adapters."""
    biases = {}
    for name, param in model.named_parameters():
        if "bias" in name:
            biases[name] = param.data.clone().cpu()
    torch.save(biases, os.path.join(output_dir, "base_biases.pt"))
    return biases


def restore_base_biases(model, base_biases):
    for name, param in model.named_parameters():
        if name in base_biases:
            param.data.copy_(base_biases[name].to(param.device))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_adapters", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="outputs/bias_adapters")
    args = parser.parse_args()

    model_cfg = ModelConfig()
    train_cfg = BiasTrainConfig(
        num_adapters=args.num_adapters,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        output_dir=args.output_dir,
    )

    print(f"Loading and quantizing {model_cfg.model_name}...")
    model, tokenizer = get_quantized_model(model_cfg)
    model = freeze_all_except_bias(model)

    print("Preparing training data...")
    train_dataset, _ = get_training_data(
        train_cfg.dataset_name, tokenizer, train_cfg.max_seq_length
    )

    os.makedirs(train_cfg.output_dir, exist_ok=True)
    base_biases = save_base_biases(model, train_cfg.output_dir)

    adapters = []
    for i in range(train_cfg.num_adapters):
        restore_base_biases(model, base_biases)
        adapter = train_one_adapter(model, train_dataset, train_cfg, i)
        adapters.append(adapter)

    meta = {
        "model": model_cfg.model_name,
        "num_adapters": train_cfg.num_adapters,
        "learning_rate": train_cfg.learning_rate,
        "num_epochs": train_cfg.num_epochs,
        "dataset": train_cfg.dataset_name,
    }
    with open(os.path.join(train_cfg.output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDone. {train_cfg.num_adapters} adapters saved to {train_cfg.output_dir}")


if __name__ == "__main__":
    main()
