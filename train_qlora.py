"""QLoRA baseline for comparison with bias-only adapters."""

import argparse

from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

from config import ModelConfig, QLoRAConfig
from data_utils import get_training_data
from model_utils import get_quantized_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="outputs/qlora")
    args = parser.parse_args()

    model_cfg = ModelConfig()
    lora_cfg = QLoRAConfig(
        lora_rank=args.lora_rank,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        output_dir=args.output_dir,
    )

    print(f"Loading and quantizing {model_cfg.model_name}...")
    model, tokenizer = get_quantized_model(model_cfg)

    peft_config = LoraConfig(
        r=lora_cfg.lora_rank,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=lora_cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    print("Preparing training data...")
    train_dataset, eval_dataset = get_training_data(
        "tatsu-lab/alpaca", tokenizer, max_seq_length=512
    )

    training_args = TrainingArguments(
        output_dir=lora_cfg.output_dir,
        num_train_epochs=lora_cfg.num_epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=lora_cfg.learning_rate,
        bf16=True,
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="epoch",
        warmup_ratio=0.05,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    trainer.train()
    model.save_pretrained(lora_cfg.output_dir)
    print(f"QLoRA adapter saved to {lora_cfg.output_dir}")


if __name__ == "__main__":
    main()
