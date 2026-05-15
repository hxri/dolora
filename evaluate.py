"""Evaluate quantized model with different adapter strategies."""

import argparse
import json
import os

import lm_eval
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import EvalConfig, ModelConfig
from model_utils import get_quantized_model, load_bias_adapter


class BiasAdapterLM(lm_eval.api.model.LM):
    """Wrapper so lm-eval-harness can run our bias-adapted model."""

    def __init__(self, model, tokenizer, batch_size=4):
        super().__init__()
        self._model = model
        self._tokenizer = tokenizer
        self._batch_size = batch_size

    @property
    def eot_token_id(self):
        return self._tokenizer.eos_token_id

    @property
    def max_length(self):
        return 2048

    @property
    def max_gen_toks(self):
        return 256

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return self._model.device

    def tok_encode(self, string, **kwargs):
        return self._tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens, **kwargs):
        return self._tokenizer.decode(tokens)

    def _loglikelihood_tokens(self, requests, **kwargs):
        results = []
        for context, continuation in tqdm(requests, desc="loglikelihood"):
            ctx_ids = torch.tensor([context], device=self.device)
            cont_ids = torch.tensor([continuation], device=self.device)
            input_ids = torch.cat([ctx_ids, cont_ids], dim=1)

            with torch.no_grad():
                outputs = self._model(input_ids)
                logits = outputs.logits

            ctx_len = ctx_ids.shape[1]
            cont_logits = logits[:, ctx_len - 1 : -1, :]
            cont_targets = cont_ids

            log_probs = torch.nn.functional.log_softmax(cont_logits, dim=-1)
            token_log_probs = log_probs.gather(2, cont_targets.unsqueeze(-1)).squeeze(-1)
            total_log_prob = token_log_probs.sum().item()
            is_greedy = (cont_logits.argmax(dim=-1) == cont_targets).all().item()

            results.append((total_log_prob, is_greedy))
        return results

    def generate_until(self, requests, **kwargs):
        results = []
        for context, gen_kwargs in tqdm(requests, desc="generate"):
            input_ids = torch.tensor([context], device=self.device)
            max_new = gen_kwargs.get("max_gen_toks", self.max_gen_toks)
            stop = gen_kwargs.get("until", [self._tokenizer.eos_token])

            with torch.no_grad():
                output = self._model.generate(
                    input_ids,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=self._tokenizer.pad_token_id,
                )
            generated = self._tokenizer.decode(
                output[0][input_ids.shape[1]:], skip_special_tokens=True
            )
            for s in stop:
                if s in generated:
                    generated = generated[:generated.index(s)]
            results.append(generated)
        return results

    def loglikelihood_rolling(self, requests, **kwargs):
        results = []
        for (string,) in tqdm(requests, desc="rolling_ll"):
            input_ids = self._tokenizer.encode(string, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self._model(input_ids)
            logits = outputs.logits[:, :-1, :]
            targets = input_ids[:, 1:]
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
            token_lps = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
            results.append((token_lps.sum().item(),))
        return results


def compute_perplexity(model, tokenizer, num_samples=500, max_length=512):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:num_samples]

    total_nll = 0.0
    total_tokens = 0

    model.eval()
    for text in tqdm(texts, desc="Perplexity"):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        seq_len = inputs["input_ids"].shape[1]
        total_nll += outputs.loss.item() * seq_len
        total_tokens += seq_len

    return torch.exp(torch.tensor(total_nll / total_tokens)).item()


def run_lm_eval(model, tokenizer, tasks, batch_size=4):
    lm = BiasAdapterLM(model, tokenizer, batch_size=batch_size)
    results = lm_eval.simple_evaluate(model=lm, tasks=tasks, batch_size=batch_size)
    return results["results"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_path", type=str, default=None,
                        help="Path to a bias_adapter.pt or ensemble .pt file")
    parser.add_argument("--qlora_path", type=str, default=None,
                        help="Path to QLoRA adapter dir (for baseline comparison)")
    parser.add_argument("--run_benchmarks", action="store_true")
    parser.add_argument("--run_perplexity", action="store_true")
    parser.add_argument("--output_file", type=str, default="outputs/eval_results.json")
    args = parser.parse_args()

    eval_cfg = EvalConfig()
    model_cfg = ModelConfig()

    print(f"Loading quantized {model_cfg.model_name}...")

    if args.qlora_path:
        from peft import PeftModel
        model, tokenizer = get_quantized_model(model_cfg)
        model = PeftModel.from_pretrained(model, args.qlora_path)
        label = "qlora"
    elif args.adapter_path:
        model, tokenizer = get_quantized_model(model_cfg)
        adapter = torch.load(args.adapter_path, map_location="cpu", weights_only=True)
        model = load_bias_adapter(model, adapter)
        label = "bias_adapter"
    else:
        model, tokenizer = get_quantized_model(model_cfg)
        label = "baseline_4bit"

    results = {"method": label}

    if args.run_perplexity:
        print("\n--- Computing perplexity ---")
        ppl = compute_perplexity(model, tokenizer, eval_cfg.num_perplexity_samples)
        results["perplexity"] = ppl
        print(f"Perplexity: {ppl:.2f}")

    if args.run_benchmarks:
        print("\n--- Running lm-eval benchmarks ---")
        bench = run_lm_eval(model, tokenizer, eval_cfg.eval_tasks, eval_cfg.eval_batch_size)
        results["benchmarks"] = bench
        for task, metrics in bench.items():
            print(f"{task}: {metrics}")

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()
