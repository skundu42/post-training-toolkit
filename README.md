# Post-Training Toolkit (OpenAI Fine-Tuning Export + vLLM Physics Ceilings + GRPO Examples)

Zero-dependency utilities for teams migrating off OpenAI fine-tuning (self-serve cutoff **December 15, 2026**; `ft:gpt-4o` / `ft:gpt-4.1` shutdown **January 14, 2027**), sizing vLLM multi-LoRA deployments, and running verifiable GRPO RL + CI quality gates.

Built by [Tensorant](https://tensorant.io) (post-training platform for SFT, DPO, GRPO RL, statistical evals, and Multi-LoRA serving on managed GPUs or your own AWS/Azure/GCP/RunPod/Lambda/Verda accounts).

## 1. Export OpenAI Fine-Tuning Jobs & Capture Live Baseline Answers

OpenAI does not allow exporting fine-tuned weights, and existing `ft:gpt-4o` / `ft:gpt-4.1` models stop answering on **January 14, 2027**. Run this script *while your fine-tune still answers* to back up your JSONL datasets and record held-out baseline answers:

```bash
export OPENAI_API_KEY="sk-..."

# 1. Export all fine-tuning job metadata + training/validation JSONL files
python3 openai_ft_export.py --out ./openai-ft-backup

# 2. Capture deterministic (temperature=0) baseline outputs on your held-out test split
python3 openai_ft_export.py \
  --out ./openai-ft-backup \
  --capture-baseline ft:gpt-4o-mini-2024-07-18:your-org::id \
  --test-file ./openai-ft-backup/files/file-val.jsonl \
  --limit 150
```

Full step-by-step migration guide: [Migrate OpenAI fine-tuning to open models](https://tensorant.io/migrate/openai-fine-tuning)

## 2. vLLM Hardware Physics & Multi-LoRA Warm Pool Calculator

Compute VRAM fit, KV cache concurrency, BF16 vs. FP8 decode bandwidth rooflines, and per-adapter Multi-LoRA warm pool costs before renting GPUs:

```bash
python3 vllm_physics.py \
  --model qwen3-8b \
  --gpu l40s \
  --precision fp8 \
  --context 8192 \
  --concurrency 16 \
  --loras 12
```

Interactive web calculator (with live GPU pricing & copyable vLLM flags): [tensorant.io/tools/vllm-calculator](https://tensorant.io/tools/vllm-calculator)

## 3. GRPO RL Verifier & CI Evaluation Gate Examples

- [`examples/grpo_json_reward.py`](examples/grpo_json_reward.py): Sandboxed Python `score(answer, reference)` verifier for structured JSON extraction with GRPO RL.
- [`examples/ci_eval_gate.yml`](examples/ci_eval_gate.yml): GitHub Actions workflow that blocks model promotion unless the tuned adapter clears a statistical confidence threshold over the baseline.

## Connect From Your Coding Agent (MCP)

```bash
claude mcp add --transport http tensorant https://mcp.tensorant.io/mcp
```

- Docs: [tensorant.io/docs](https://tensorant.io/docs)
- vLLM Calculator: [tensorant.io/tools/vllm-calculator](https://tensorant.io/tools/vllm-calculator)
- OpenAI Migration Guide: [tensorant.io/migrate/openai-fine-tuning](https://tensorant.io/migrate/openai-fine-tuning)
