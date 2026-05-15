import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import ModelConfig


def get_quantized_model(cfg: ModelConfig = ModelConfig()):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=(cfg.quantization_bits == 4),
        bnb_4bit_quant_type=cfg.bnb_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_double_quant,
        bnb_4bit_compute_dtype=getattr(torch, cfg.compute_dtype),
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=getattr(torch, cfg.compute_dtype),
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


def freeze_all_except_bias(model):
    trainable_count = 0
    total_count = 0
    for name, param in model.named_parameters():
        total_count += param.numel()
        if "bias" in name and param.requires_grad:
            param.requires_grad = True
            trainable_count += param.numel()
        else:
            param.requires_grad = False

    print(f"Trainable params: {trainable_count:,} / {total_count:,} "
          f"({100 * trainable_count / total_count:.4f}%)")
    return model


def extract_bias_adapter(model) -> dict[str, torch.Tensor]:
    adapter = {}
    for name, param in model.named_parameters():
        if "bias" in name and param.requires_grad:
            adapter[name] = param.data.clone().cpu()
    return adapter


def load_bias_adapter(model, adapter: dict[str, torch.Tensor]):
    state = model.state_dict()
    for name, value in adapter.items():
        if name in state:
            state[name] = value.to(state[name].device)
    model.load_state_dict(state, strict=False)
    return model
