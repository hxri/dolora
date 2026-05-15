#!/bin/bash
set -euo pipefail

echo "============================================"
echo "  BQLoRA: Bias-Only Adapter Ensemble on Qwen3-4B"
echo "============================================"

NUM_ADAPTERS=${NUM_ADAPTERS:-5}
BIAS_LR=${BIAS_LR:-1e-3}
LORA_LR=${LORA_LR:-2e-4}
EPOCHS=${EPOCHS:-1}
DIFF_EPOCHS=${DIFF_EPOCHS:-500}
DIFF_HIDDEN=${DIFF_HIDDEN:-1024}
DIFF_NOISE_LEVEL=${DIFF_NOISE_LEVEL:-100}

# ── Step 1: Baseline evaluation (quantized, no fine-tuning) ──
echo -e "\n[1/7] Evaluating 4-bit baseline..."
python evaluate.py \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_baseline.json

# ── Step 2: Train N bias-only adapters ──
echo -e "\n[2/7] Training ${NUM_ADAPTERS} bias-only adapters..."
python train_bias.py \
    --num_adapters "$NUM_ADAPTERS" \
    --learning_rate "$BIAS_LR" \
    --num_epochs "$EPOCHS"

# ── Step 3: Evaluate single adapter + ensembles ──
echo -e "\n[3/7] Evaluating single bias adapter (adapter_0)..."
python evaluate.py \
    --adapter_path outputs/bias_adapters/adapter_0/bias_adapter.pt \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_bias_single.json

echo -e "\n[3b/7] Ensembling adapters..."
for strategy in average median trim_mean; do
    python ensemble.py \
        --adapter_dir outputs/bias_adapters \
        --num_adapters "$NUM_ADAPTERS" \
        --strategy "$strategy"

    echo "Evaluating ensemble (${strategy})..."
    python evaluate.py \
        --adapter_path "outputs/ensembled/ensemble_${strategy}.pt" \
        --run_perplexity \
        --run_benchmarks \
        --output_file "outputs/results_ensemble_${strategy}.json"
done

# ── Step 4: Train diffusion model over bias adapter space ──
echo -e "\n[4/7] Training diffusion model over adapter space..."
python diffusion_adapter.py train \
    --adapter_dir outputs/bias_adapters \
    --num_adapters "$NUM_ADAPTERS" \
    --output_dir outputs/diffusion \
    --epochs "$DIFF_EPOCHS" \
    --hidden_dim "$DIFF_HIDDEN"

# ── Step 5: Sample + denoise adapters from diffusion model ──
echo -e "\n[5/7] Sampling adapter from diffusion model..."
python diffusion_adapter.py sample \
    --diffusion_path outputs/diffusion/diffusion_model.pt \
    --num_samples 1 \
    --output_dir outputs/diffusion_sampled

echo "Evaluating diffusion-sampled adapter..."
python evaluate.py \
    --adapter_path outputs/diffusion_sampled/sampled_adapter_0.pt \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_diffusion_sampled.json

echo -e "\nDenoising averaged ensemble via diffusion..."
python diffusion_adapter.py denoise \
    --diffusion_path outputs/diffusion/diffusion_model.pt \
    --adapter_path outputs/ensembled/ensemble_average.pt \
    --noise_level "$DIFF_NOISE_LEVEL" \
    --output_dir outputs/diffusion_denoised

echo "Evaluating diffusion-denoised adapter..."
python evaluate.py \
    --adapter_path outputs/diffusion_denoised/denoised_adapter.pt \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_diffusion_denoised.json

# ── Step 6: QLoRA baseline ──
echo -e "\n[6/7] Training QLoRA baseline..."
python train_qlora.py \
    --learning_rate "$LORA_LR" \
    --num_epochs "$EPOCHS"

echo "Evaluating QLoRA..."
python evaluate.py \
    --qlora_path outputs/qlora \
    --run_perplexity \
    --run_benchmarks \
    --output_file outputs/results_qlora.json

# ── Step 7: Summary ──
echo -e "\n[7/7] Collecting results..."
python -c "
import json, glob, os

results = []
for f in sorted(glob.glob('outputs/results_*.json')):
    with open(f) as fh:
        r = json.load(fh)
        r['file'] = os.path.basename(f)
        results.append(r)

print()
print(f\"{'Method':<30} {'Perplexity':>12} {'MMLU':>10} {'HellaSwag':>10}\")
print('-' * 72)
for r in results:
    ppl = r.get('perplexity', 'N/A')
    ppl_str = f'{ppl:.2f}' if isinstance(ppl, float) else ppl
    benchmarks = r.get('benchmarks', {})
    mmlu = benchmarks.get('mmlu', {}).get('acc,none', 'N/A')
    hella = benchmarks.get('hellaswag', {}).get('acc_norm,none', 'N/A')
    mmlu_str = f'{mmlu:.4f}' if isinstance(mmlu, float) else str(mmlu)
    hella_str = f'{hella:.4f}' if isinstance(hella, float) else str(hella)
    print(f\"{r['method']:<30} {ppl_str:>12} {mmlu_str:>10} {hella_str:>10}\")
print()
"

echo "Done! All results saved to outputs/"
