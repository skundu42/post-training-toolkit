#!/usr/bin/env python3
"""Zero-dependency vLLM hardware physics roofline & Multi-LoRA warm pool calculator.

Interactive web version: https://tensorant.io/tools/vllm-calculator

Usage:
    python3 vllm_physics.py --model qwen3-8b --gpu l40s --precision fp8 --context 8192 --concurrency 16 --loras 12
"""
from __future__ import annotations

import argparse
import math

GPUS = {
    "l4": {"label": "NVIDIA L4 (24 GB)", "vram": 24.0, "bw": 300.0, "bf16": 121.0, "fp8": 242.0, "has_fp8": True, "hr": 0.69},
    "4090": {"label": "RTX 4090 (24 GB)", "vram": 24.0, "bw": 1008.0, "bf16": 330.0, "fp8": 660.0, "has_fp8": True, "hr": 0.59},
    "l40s": {"label": "NVIDIA L40S (48 GB)", "vram": 48.0, "bw": 864.0, "bf16": 362.0, "fp8": 733.0, "has_fp8": True, "hr": 1.09},
    "a100-80": {"label": "A100 80GB", "vram": 80.0, "bw": 2039.0, "bf16": 312.0, "fp8": 312.0, "has_fp8": False, "hr": 1.64},
    "pro6000": {"label": "RTX PRO 6000 (96 GB)", "vram": 96.0, "bw": 1792.0, "bf16": 504.0, "fp8": 1008.0, "has_fp8": True, "hr": 1.84},
    "h100": {"label": "H100 80GB HBM3", "vram": 80.0, "bw": 3350.0, "bf16": 989.0, "fp8": 1979.0, "has_fp8": True, "hr": 2.69},
    "h200": {"label": "H200 (141 GB)", "vram": 141.0, "bw": 4800.0, "bf16": 989.0, "fp8": 1979.0, "has_fp8": True, "hr": 3.59},
    "b200": {"label": "B200 (180 GB)", "vram": 180.0, "bw": 8000.0, "bf16": 2250.0, "fp8": 4500.0, "has_fp8": True, "hr": 5.49},
}

MODELS = {
    "qwen3-4b": {"total": 4.02, "active": 4.02, "kv_kb": 144.0},
    "qwen3-8b": {"total": 8.19, "active": 8.19, "kv_kb": 144.0},
    "qwen3-14b": {"total": 14.77, "active": 14.77, "kv_kb": 160.0},
    "qwen3-32b": {"total": 32.76, "active": 32.76, "kv_kb": 256.0},
    "qwen4-35b-a3b": {"total": 35.0, "active": 3.0, "kv_kb": 128.0},
    "llama-3.1-8b": {"total": 8.03, "active": 8.03, "kv_kb": 128.0},
    "llama-3.1-70b": {"total": 70.55, "active": 70.55, "kv_kb": 320.0},
    "gemma-4-12b": {"total": 12.2, "active": 12.2, "kv_kb": 192.0},
    "gemma-4-27b": {"total": 27.4, "active": 27.4, "kv_kb": 288.0},
}


def main() -> None:
    p = argparse.ArgumentParser(description="Compute vLLM hardware physics ceilings and Multi-LoRA economics.")
    p.add_argument("--model", choices=sorted(MODELS), default="qwen3-8b")
    p.add_argument("--gpu", choices=sorted(GPUS), default="l40s")
    p.add_argument("--gpu-count", type=int, default=1)
    p.add_argument("--precision", choices=["bf16", "fp8"], default="fp8")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--util", type=float, default=0.90)
    p.add_argument("--loras", type=int, default=8)
    p.add_argument("--lora-rank", type=int, default=16)
    args = p.parse_args()

    m = MODELS[args.model]
    g = GPUS[args.gpu]
    fp8 = args.precision == "fp8" and g["has_fp8"]
    w_bytes = 1.0 if fp8 else 2.0
    kv_kb = m["kv_kb"] * (0.5 if fp8 else 1.0)

    total_vram = g["vram"] * args.gpu_count
    usable_vram = total_vram * args.util
    weight_gb = m["total"] * w_bytes
    per_lora_gb = max(0.03, (m["total"] / 8.0) * (args.lora_rank / 16.0) * 0.085)
    lora_gb = min(args.loras, 32) * per_lora_gb
    overhead_gb = 2.5 * args.gpu_count
    kv_gb = max(0.0, usable_vram - weight_gb - lora_gb - overhead_gb)
    fits = usable_vram > weight_gb + lora_gb + overhead_gb

    max_streams = math.floor((kv_gb * 1024 * 1024) / kv_kb / args.context) if kv_gb > 0 else 0
    tp_bw = 0.88 if args.gpu_count > 1 else 1.0
    tp_cmp = 0.90 if args.gpu_count > 1 else 1.0
    eff_bw = g["bw"] * args.gpu_count * tp_bw * 0.85
    eff_tflops = (g["fp8"] if fp8 else g["bf16"]) * args.gpu_count * tp_cmp

    active_w_gb = m["active"] * w_bytes
    kv_read_gb = (kv_kb * (args.context * 0.5)) / (1024 * 1024)
    c1_tps = eff_bw / max(0.05, active_w_gb + kv_read_gb) if fits else 0.0
    bw_batch_tps = (eff_bw / max(0.05, active_w_gb + kv_read_gb * args.concurrency)) * args.concurrency
    cmp_batch_tps = (eff_tflops * 1e12 * 0.72) / (2.0 * m["active"] * 1e9)
    conc_tps = min(bw_batch_tps, cmp_batch_tps) if fits else 0.0

    pool_monthly = g["hr"] * args.gpu_count * 730
    per_adapter = pool_monthly / max(1, args.loras)

    print(f"Model: {args.model} | GPU: {args.gpu_count}x {g['label']} | Precision: {'FP8' if fp8 else 'BF16'}")
    print(f"Status: {'FITS' if fits else 'OUT OF VRAM'}")
    print(f"VRAM: weights={weight_gb:.2f} GB, loras={lora_gb:.2f} GB, overhead={overhead_gb:.1f} GB, KV={kv_gb:.2f} GB / {usable_vram:.1f} GB usable")
    print(f"Max full-context streams ({args.context} tok): {max_streams}")
    print(f"Decode roofline: c=1 -> {c1_tps:.1f} tok/s | c={args.concurrency} -> {conc_tps:.1f} tok/s ({conc_tps/max(1,args.concurrency):.1f}/stream)")
    if args.loras > 1:
        print(f"Multi-LoRA warm pool ({args.loras} adapters): ${per_adapter:.0f}/mo per adapter vs ${pool_monthly:.0f}/mo dedicated")
    print("\nInteractive calculator & autonomous vLLM tuning: https://tensorant.io/tools/vllm-calculator")


if __name__ == "__main__":
    main()
