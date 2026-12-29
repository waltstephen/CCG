#!/usr/bin/env python
"""Appendix C: inference VRAM and latency of CCG (and the RoBERTa baseline) on one GPU.

Setting: FP16 weights + FP16 mixed precision, batch of 32 documents, 256 tokens each, the RCV1 label set (L = 101),
one A100; reported: peak VRAM and latency per batch. Inference only: no counterfactual samples,
no augmented views. The model is built exactly as for training (Trainer on a real prepared dataset, so the label
graph, player partition and SEM tensors have their real shapes); cost does not depend on trained weight values,
so the freshly initialised model is timed. The batch is the first 32 test documents, padded/truncated to 256 tokens.

  python scripts/bench_inference.py                                       # CCG (configs/ccg.json) on data/rcv1
  python scripts/bench_inference.py --data-dir data/rcv1 --out work/inference_cost.json \
      --variant roberta configs/roberta.json --variant ccg configs/ccg.json [section.key=value ...]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ccg.config import load_config  # noqa: E402
from ccg.data import load_prepared  # noqa: E402
from ccg.training.trainer import Trainer  # noqa: E402


def _process_gpu_mb() -> float | None:
    """Total device memory of this process as seen by the driver (includes the CUDA context); None if the
    driver cannot map our pid (containers with a separate pid namespace)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        pid, _, mem = line.partition(",")
        if pid.strip() == str(os.getpid()):
            return float(mem)
    return None


def _timed(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def bench(name: str, config: str, overrides: list[str], args) -> dict:
    cfg = load_config(config, [f"data.dataset_dir={args.data_dir}", *overrides])
    data = load_prepared(cfg.data.dataset_dir)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    trainer = Trainer(cfg, data, device="cuda")
    model = trainer.model.half().eval()
    texts = [ex["text"] for ex in data.splits["test"][: args.batch_size]]
    enc = trainer.tokenizer(texts, padding="max_length", truncation=True, max_length=args.seq_len, return_tensors="pt")
    ids, mask = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
    n_params = sum(p.numel() for p in model.parameters())
    weights_mb = (torch.cuda.memory_allocated() - base) / 2**20

    @torch.no_grad()
    def full():
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(ids, mask)
            logits = out if isinstance(out, torch.Tensor) else out.logits
            return torch.sigmoid(logits.float())

    @torch.no_grad()
    def encoder_only():
        with torch.autocast("cuda", dtype=torch.float16):
            return model.backbone(input_ids=ids, attention_mask=mask).pooled

    torch.cuda.reset_peak_memory_stats()
    t_full = _timed(full, args.warmup, args.iters)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30
    proc_mb = _process_gpu_mb()
    t_enc = _timed(encoder_only, args.warmup, args.iters)
    res = {
        "variant": name, "config": config, "overrides": overrides, "dataset_dir": args.data_dir,
        "num_labels": trainer.L, "n_players": getattr(cfg.model, "n_players", None), "params_M": n_params / 1e6,
        "batch_size": int(ids.size(0)), "seq_len": int(ids.size(1)), "precision": "fp16 weights + fp16 autocast",
        "weights_and_buffers_MB": weights_mb,
        "peak_allocated_GB": peak_alloc, "peak_reserved_GB": peak_reserved,
        "process_total_GB": None if proc_mb is None else proc_mb / 1024,
        "latency_ms_median": statistics.median(t_full), "latency_ms_mean": statistics.fmean(t_full),
        "latency_ms_p90": sorted(t_full)[int(0.9 * len(t_full)) - 1],
        "encoder_only_ms_median": statistics.median(t_enc),
        "throughput_docs_per_s": ids.size(0) / (statistics.median(t_full) / 1e3),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
    }
    del trainer, model
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/rcv1")
    ap.add_argument("--out", default=None, help="also write the results (JSON list) here")
    ap.add_argument("--variant", nargs="+", action="append", default=None, metavar=("NAME CONFIG", "OVERRIDE"),
                    help="default: ccg configs/ccg.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    results = []
    for spec in args.variant or [["ccg", "configs/ccg.json"]]:
        if len(spec) < 2:
            raise SystemExit(f"--variant needs NAME CONFIG [overrides], got {spec}")
        r = bench(spec[0], spec[1], spec[2:], args)
        print(json.dumps(r), flush=True)
        results.append(r)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
