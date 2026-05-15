from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen3-4B"
    quantization_bits: int = 4
    bnb_quant_type: str = "nf4"
    bnb_double_quant: bool = True
    compute_dtype: str = "bfloat16"


@dataclass
class BiasTrainConfig:
    dataset_name: str = "tatsu-lab/alpaca"
    max_seq_length: int = 512
    num_adapters: int = 5
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-3
    num_epochs: int = 1
    warmup_ratio: float = 0.05
    output_dir: str = "outputs/bias_adapters"
    seed_base: int = 42


@dataclass
class QLoRAConfig:
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    learning_rate: float = 2e-4
    num_epochs: int = 1
    output_dir: str = "outputs/qlora"


@dataclass
class EvalConfig:
    eval_tasks: list[str] = field(
        default_factory=lambda: ["mmlu", "hellaswag"]
    )
    perplexity_dataset: str = "wikitext"
    perplexity_split: str = "test"
    num_perplexity_samples: int = 500
    eval_batch_size: int = 4
