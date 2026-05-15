# BQLoRA: Bias-Only Adapter Ensembles with Diffusion Generation

Fine-tune a 4-bit quantized Qwen3-4B by training only bias parameters, ensembling
multiple bias adapters, and using a diffusion model to generate or refine adapters
in parameter space.

## Prerequisites

- NVIDIA GPU with >= 12 GB VRAM (tested on RTX 3090 / A100)
- CUDA 12.x + PyTorch 2.1+
- Python 3.10+

## Setup

```bash
cd ~/research/bqlora
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run will download Qwen3-4B (~8 GB) from HuggingFace. Set `HF_TOKEN` if
needed:

```bash
export HF_TOKEN=your_token_here
```

## Quick start — run everything

```bash
bash run_experiment.sh
```

This takes roughly 4-6 hours on a single GPU and runs all 7 steps below
end-to-end, printing a final comparison table.

Override defaults with environment variables:

```bash
NUM_ADAPTERS=10 EPOCHS=2 DIFF_EPOCHS=1000 bash run_experiment.sh
```

## Step-by-step guide

### Step 1: Evaluate the 4-bit baseline (no fine-tuning)

Establishes the quality floor — how well does Qwen3-4B perform with NF4
quantization alone?

```bash
python evaluate.py \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_baseline.json
```

Expected output: `results_baseline.json` with perplexity + MMLU/HellaSwag scores.

### Step 2: Train N bias-only adapters

Quantizes Qwen3-4B to 4-bit, freezes everything except bias terms, and trains
N independent adapters on different data shards of Alpaca.

```bash
python train_bias.py \
    --num_adapters 5 \
    --learning_rate 1e-3 \
    --num_epochs 1 \
    --output_dir outputs/bias_adapters
```

Each adapter trains only ~0.05% of parameters. On a single GPU, each adapter
takes roughly 15-20 minutes.

Output structure:
```
outputs/bias_adapters/
├── base_biases.pt          # original biases (for resetting between runs)
├── meta.json               # training metadata
├── adapter_0/bias_adapter.pt
├── adapter_1/bias_adapter.pt
├── ...
└── adapter_4/bias_adapter.pt
```

### Step 3: Evaluate a single bias adapter

```bash
python evaluate.py \
    --adapter_path outputs/bias_adapters/adapter_0/bias_adapter.pt \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_bias_single.json
```

### Step 4: Ensemble bias adapters

Merge the N adapters using different strategies and evaluate each.

```bash
# Available strategies: average, median, trim_mean
python ensemble.py \
    --adapter_dir outputs/bias_adapters \
    --num_adapters 5 \
    --strategy average

python evaluate.py \
    --adapter_path outputs/ensembled/ensemble_average.pt \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_ensemble_average.json
```

Repeat for `median` and `trim_mean` to compare robustness.

### Step 5: Train the diffusion model over adapter space

This is the novel part. We flatten each bias adapter into a 1D vector and train
a small denoising diffusion model (DDPM with cosine schedule) to learn the
distribution of "good adapters."

Since we only have N training adapters, we augment via interpolation + noise to
create ~500 synthetic adapter variations.

```bash
python diffusion_adapter.py train \
    --adapter_dir outputs/bias_adapters \
    --num_adapters 5 \
    --output_dir outputs/diffusion \
    --epochs 500 \
    --hidden_dim 1024 \
    --lr 1e-4 \
    --augment_factor 100 \
    --batch_size 32
```

The denoiser is a lightweight MLP (~4M params) — training takes a few minutes
on GPU, not hours.

### Step 6: Generate and refine adapters with diffusion

Two modes of using the trained diffusion model:

**6a. Sample a brand-new adapter from noise:**

```bash
python diffusion_adapter.py sample \
    --diffusion_path outputs/diffusion/diffusion_model.pt \
    --num_samples 1 \
    --output_dir outputs/diffusion_sampled

python evaluate.py \
    --adapter_path outputs/diffusion_sampled/sampled_adapter_0.pt \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_diffusion_sampled.json
```

**6b. Denoise an existing ensemble (refinement):**

Start from the averaged ensemble, add controlled noise, then denoise back to
the learned manifold. The `noise_level` controls how much the diffusion model
is allowed to change the adapter (higher = more creative, lower = closer to
the input).

```bash
python diffusion_adapter.py denoise \
    --diffusion_path outputs/diffusion/diffusion_model.pt \
    --adapter_path outputs/ensembled/ensemble_average.pt \
    --noise_level 100 \
    --output_dir outputs/diffusion_denoised

python evaluate.py \
    --adapter_path outputs/diffusion_denoised/denoised_adapter.pt \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_diffusion_denoised.json
```

Try different `noise_level` values (50, 100, 200, 500) to find the sweet spot
between preserving the ensemble signal and allowing diffusion to improve it.

### Step 7: Train QLoRA baseline

Standard QLoRA for comparison — this is the quality ceiling we're trying to
approach with bias-only methods.

```bash
python train_qlora.py \
    --lora_rank 16 \
    --learning_rate 2e-4 \
    --num_epochs 1 \
    --output_dir outputs/qlora

python evaluate.py \
    --qlora_path outputs/qlora \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_qlora.json
```

## Reading the results

After all steps complete, the script prints a table like:

```
Method                         Perplexity       MMLU   HellaSwag
------------------------------------------------------------------------
baseline_4bit                        X.XX     0.XXXX     0.XXXX
bias_adapter (single)                X.XX     0.XXXX     0.XXXX
ensemble_average                     X.XX     0.XXXX     0.XXXX
ensemble_median                      X.XX     0.XXXX     0.XXXX
ensemble_trim_mean                   X.XX     0.XXXX     0.XXXX
diffusion_sampled                    X.XX     0.XXXX     0.XXXX
diffusion_denoised                   X.XX     0.XXXX     0.XXXX
qlora                                X.XX     0.XXXX     0.XXXX
```

**What to look for:**

| Comparison | What it tells you |
|---|---|
| single bias vs baseline | Does bias-only fine-tuning help at all? |
| ensemble vs single bias | Does ensembling multiple bias adapters add value? |
| ensemble_average vs median vs trim_mean | Which merging strategy is most robust? |
| diffusion_sampled vs ensemble | Can diffusion generate adapters better than averaging? |
| diffusion_denoised vs ensemble | Does diffusion refinement improve a naive ensemble? |
| any bias method vs qlora | How close can bias-only methods get to LoRA quality? |
| adapter size (KB) vs qlora size (MB) | The efficiency tradeoff |

## Tuning knobs

| Parameter | Default | Effect |
|---|---|---|
| `NUM_ADAPTERS` | 5 | More adapters = more diversity for ensemble/diffusion, but linear training cost |
| `BIAS_LR` | 1e-3 | Bias-only training benefits from higher LR than LoRA |
| `EPOCHS` | 1 | More epochs risk overfitting with so few parameters |
| `DIFF_EPOCHS` | 500 | Diffusion training epochs — increase if loss hasn't converged |
| `DIFF_HIDDEN` | 1024 | Denoiser MLP width — scale with adapter dimensionality |
| `DIFF_NOISE_LEVEL` | 100 | For denoising mode: higher = more diffusion influence |

## File structure

```
bqlora/
├── config.py               # dataclass configs for all components
├── model_utils.py           # quantization, bias freezing, adapter I/O
├── data_utils.py            # dataset loading, formatting, sharding
├── train_bias.py            # train N bias-only adapters
├── ensemble.py              # merge adapters (average / median / trim_mean)
├── diffusion_adapter.py     # diffusion model: train / sample / denoise
├── train_qlora.py           # QLoRA baseline
├── evaluate.py              # perplexity + lm-eval-harness benchmarks
├── run_experiment.sh        # end-to-end experiment runner
├── requirements.txt
└── EXPERIMENT.md            # this file
```
