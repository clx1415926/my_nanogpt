import os
import gc
import json
import sys
import math
import numpy as np
from collections import defaultdict

import torch
from torch.nn import functional as F
from tqdm import tqdm

# ===== 修改成你的工程路径 =====
sys.path.insert(0, os.path.dirname(os.path.abspath(".")))
from model import GPT, GPTConfig

# =========================
# 配置区
# =========================
CKPT_PATHS = {
    "before": "/root/paddlejob/workspace/env_run/my_nanogpt/out_old/gated/ckpt.pt",   # 改前
    "after":  "/root/paddlejob/workspace/env_run/my_nanogpt/out/ckpt.pt",    # 改后
}
DATASET_PATH = "/root/paddlejob/workspace/env_run/clx/data/slim_4k_gpt2.jsonl"
FALLBACK_BIN = "data/openwebtext/val.bin"

BATCH_SIZE = 16
MAX_BATCHES = 100
USE_BF16 = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# 数据读取
# =========================
def load_all_batches(data_path, block_size, batch_size, max_batches=None):
    limit = max_batches * batch_size if max_batches else None
    chunks = []

    if data_path.endswith(".bin"):
        data = np.memmap(data_path, dtype=np.uint16, mode="r")
        total = (len(data) - block_size) // block_size
        total = min(total, limit) if limit else total
        for i in range(total):
            chunks.append(data[i * block_size:(i + 1) * block_size].tolist())
    else:
        with open(data_path, "r") as f:
            for line in f:
                obj = json.loads(line)
                ids = obj["input_ids"]
                for start in range(0, len(ids) - block_size + 1, block_size):
                    chunks.append(ids[start:start + block_size])
                if limit and len(chunks) >= limit:
                    break

    usable = (len(chunks) // batch_size) * batch_size
    chunks = chunks[:usable]
    return [chunks[i:i + batch_size] for i in range(0, usable, batch_size)]


# =========================
# 模型加载
# =========================
def load_model(ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    gptconf = GPTConfig(**checkpoint["model_args"])
    model = GPT(gptconf)

    state_dict = checkpoint["model"]
    prefix = "_orig_mod."
    for k in list(state_dict.keys()):
        if k.startswith(prefix):
            state_dict[k[len(prefix):]] = state_dict.pop(k)

    model.load_state_dict(state_dict)
    del checkpoint, state_dict
    gc.collect()

    model = model.to(device)
    if USE_BF16 and device.startswith("cuda"):
        model = model.to(torch.bfloat16)
    model.eval()
    return model


# =========================
# 统计 hook
# =========================
def make_final_ln_hook(stats):
    def hook(module, inp, out):
        if isinstance(out, tuple):
            out = out[0]
        with torch.no_grad():
            x = out.detach().float()
            stats["final_ln_max"].append(x.abs().max().item())
            stats["final_ln_std"].append(x.std().item())
    return hook


def make_lm_head_hook(stats):
    def hook(module, inp, out):
        if isinstance(out, tuple):
            out = out[0]
        with torch.no_grad():
            logits = out.detach().float()  # (B,T,V)

            stats["logits_max"].append(logits.abs().max().item())
            stats["logits_std"].append(logits.std().item())

            probs = F.softmax(logits, dim=-1)

            # token 级 entropy
            entropy = -(probs * torch.clamp(probs, min=1e-12).log()).sum(dim=-1)  # (B,T)
            stats["entropy_mean"].append(entropy.mean().item())
            stats["entropy_min"].append(entropy.min().item())

            top1_prob = probs.max(dim=-1).values
            stats["top1_prob_mean"].append(top1_prob.mean().item())
            stats["top1_prob_max"].append(top1_prob.max().item())
    return hook


# =========================
# 主统计逻辑
# =========================
def evaluate_checkpoint(name, ckpt_path):
    if not os.path.exists(ckpt_path):
        print(f"[{name}] checkpoint not found: {ckpt_path}")
        return None

    print(f"\n===== Evaluating: {name} =====")
    model = load_model(ckpt_path, DEVICE)

    dataset_path = DATASET_PATH if os.path.exists(DATASET_PATH) else FALLBACK_BIN
    if not os.path.exists(dataset_path):
        raise FileNotFoundError("No dataset found.")

    block_size = model.config.block_size
    batches = load_all_batches(dataset_path, block_size, BATCH_SIZE, MAX_BATCHES)

    stats = defaultdict(list)

    hooks = []
    hooks.append(model.transformer.ln_f.register_forward_hook(make_final_ln_hook(stats)))
    hooks.append(model.lm_head.register_forward_hook(make_lm_head_hook(stats)))

    with torch.no_grad():
        for batch in tqdm(batches, desc=name):
            X = torch.tensor(batch, dtype=torch.long, device=DEVICE)
            _ = model(X)

    for h in hooks:
        h.remove()

    def mean(xs): return float(np.mean(xs)) if xs else float("nan")
    def mx(xs): return float(np.max(xs)) if xs else float("nan")

    result = {
        "final_ln_max_mean": mean(stats["final_ln_max"]),
        "final_ln_max_max": mx(stats["final_ln_max"]),
        "final_ln_std_mean": mean(stats["final_ln_std"]),

        "logits_max_mean": mean(stats["logits_max"]),
        "logits_max_max": mx(stats["logits_max"]),
        "logits_std_mean": mean(stats["logits_std"]),

        "entropy_mean": mean(stats["entropy_mean"]),
        "entropy_min": mx([-x for x in stats["entropy_min"]]) * -1 if stats["entropy_min"] else float("nan"),

        "top1_prob_mean": mean(stats["top1_prob_mean"]),
        "top1_prob_max": mx(stats["top1_prob_max"]),
    }

    print_report(name, result)
    return result


def print_report(name, r):
    print(f"\n[{name}]")
    print(f"final_ln.out   max(mean over batches): {r['final_ln_max_mean']:.4f}")
    print(f"final_ln.out   max(global):            {r['final_ln_max_max']:.4f}")
    print(f"final_ln.out   std(mean):              {r['final_ln_std_mean']:.4f}")
    print(f"logits         max(mean over batches): {r['logits_max_mean']:.4f}")
    print(f"logits         max(global):            {r['logits_max_max']:.4f}")
    print(f"logits         std(mean):              {r['logits_std_mean']:.4f}")
    print(f"softmax entropy mean:                  {r['entropy_mean']:.4f}")
    print(f"softmax entropy min:                   {r['entropy_min']:.4f}")
    print(f"top1 prob mean:                        {r['top1_prob_mean']:.4f}")
    print(f"top1 prob max:                         {r['top1_prob_max']:.4f}")


def compare_results(before, after):
    if before is None or after is None:
        return

    print("\n===== Compare: before -> after =====")
    keys = [
        "final_ln_max_max",
        "final_ln_std_mean",
        "logits_max_max",
        "logits_std_mean",
        "entropy_mean",
        "top1_prob_mean",
    ]
    for k in keys:
        b = before[k]
        a = after[k]
        ratio = a / b if (b != 0 and not math.isnan(b) and not math.isnan(a)) else float("nan")
        print(f"{k:20s}: {b:.4f} -> {a:.4f}   (ratio={ratio:.4f})")


if __name__ == "__main__":
    results = {}
    for name, path in CKPT_PATHS.items():
        results[name] = evaluate_checkpoint(name, path)

    if "before" in results and "after" in results:
        compare_results(results["before"], results["after"])