import torch
import torch.multiprocessing as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
import os, gc, json, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig

# ── 配置 ─────────────────────────────────────────────────────────────
CHECKPOINT_PATH = "/root/paddlejob/workspace/env_run/my_nanogpt/out-gpt2-medium/ckpt.pt"
DATASET_PATH    = "/root/paddlejob/workspace/env_run/my_nanogpt/data/slim_4k_gpt2.jsonl"
FALLBACK_BIN    = "data/openwebtext/val.bin"
BATCH_SIZE      = 32
USE_BF16        = True
NUM_GPUS        = None
MAX_BATCHES     = None
OUTPUT_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

LN_EPS          = 1e-5
# ────────────────────────────────────────────────────────────────────


# =========================
# 数据读取（不改）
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
# 模型加载（不改）
# =========================
def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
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
    if USE_BF16:
        model = model.to(torch.bfloat16)
    model.eval()
    return model


# =========================
# Hook：只保留验证猜想所需的统计
#   1) 全模块输出 |max|（用于 max_activations.png + TopK）
#   2) 每层 LN 输入：std_p1 与 zmax_max（用于判断是否 std 塌缩 + z 极端）
#   3) final_ln：额外关心（用于解释 250）
# =========================
def _flat_BT_C(x: torch.Tensor) -> torch.Tensor:
    # (B,T,C) -> (B*T,C); (B,T,nh,hs)->(B*T,nh*hs)
    if x.dim() == 2:
        return x
    if x.dim() == 3:
        B, T, C = x.shape
        return x.reshape(B * T, C)
    if x.dim() == 4:
        B, T, nh, hs = x.shape
        return x.reshape(B * T, nh * hs)
    return x.reshape(-1, x.shape[-1])


def make_max_hook(name, stats):
    def hook(module, inp, out):
        if isinstance(out, tuple):
            out = out[0]
        with torch.no_grad():
            x = _flat_BT_C(out.detach().float())
            stats["max_abs"][name] = max(stats["max_abs"][name], float(x.abs().max().item()))
    return hook


def make_ln_in_hook(name, stats, eps=LN_EPS):
    def hook(module, inp):
        x = inp[0]
        with torch.no_grad():
            x = _flat_BT_C(x.detach().float())  # (N,C)
            mu = x.mean(dim=-1, keepdim=True)
            var = x.var(dim=-1, keepdim=True, unbiased=False)
            std = torch.sqrt(var).squeeze(-1)    # (N,)
            z = (x - mu) / torch.sqrt(var + eps) # (N,C)
            zmax = z.abs().max(dim=-1).values    # (N,)

            stats["ln_in_std_p1"][name] = float(torch.quantile(std, 0.01).item())
            stats["ln_in_std_min"][name] = float(std.min().item())
            stats["ln_in_zmax_max"][name] = max(stats["ln_in_zmax_max"][name], float(zmax.max().item()))
    return hook


def register_hooks(model, stats):
    hooks = []
    # 只挑关键模块，减少噪声与开销
    hooks.append(model.transformer.wte.register_forward_hook(make_max_hook("embedding.token", stats)))
    hooks.append(model.transformer.wpe.register_forward_hook(make_max_hook("embedding.position", stats)))

    for i, block in enumerate(model.transformer.h):
        # LN 输入（验证 std 是否塌缩、z 是否极端）
        hooks.append(block.ln_1.register_forward_pre_hook(make_ln_in_hook(f"block_{i}.ln_1", stats)))
        hooks.append(block.ln_2.register_forward_pre_hook(make_ln_in_hook(f"block_{i}.ln_2", stats)))

        # 输出 max（用于全局 max_activations）
        hooks.append(block.ln_1.register_forward_hook(make_max_hook(f"block_{i}.ln_1.out", stats)))
        hooks.append(block.attn.register_forward_hook(make_max_hook(f"block_{i}.attn.out", stats)))
        hooks.append(block.ln_2.register_forward_hook(make_max_hook(f"block_{i}.ln_2.out", stats)))
        hooks.append(block.mlp.c_proj.register_forward_hook(make_max_hook(f"block_{i}.mlp.proj", stats)))
        hooks.append(block.register_forward_hook(make_max_hook(f"block_{i}.block.out", stats)))

    # final ln：输入 + 输出都要
    hooks.append(model.transformer.ln_f.register_forward_pre_hook(make_ln_in_hook("final_ln", stats)))
    hooks.append(model.transformer.ln_f.register_forward_hook(make_max_hook("final_ln.out", stats)))

    hooks.append(model.lm_head.register_forward_hook(make_max_hook("lm_head", stats)))
    return hooks


# =========================
# 可视化（只输出必要图片）
#   - max_activations.png  (你要求保留)
#   - ln1_input_std_p1_depth.png
#   - ln1_input_zmax_depth.png
# =========================
def save_figures(stats, output_dir, n_layer):
    os.makedirs(output_dir, exist_ok=True)

    # 1) max_activations.png
    names = sorted(stats["max_abs"].keys())
    vals = [stats["max_abs"][k] for k in names]
    plt.figure(figsize=(20, 8))
    plt.bar(range(len(names)), vals)
    plt.xticks(range(len(names)), names, rotation=90, fontsize=7)
    plt.ylabel("Max |activation|")
    plt.title("Max Activation Across Selected Modules")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "max_activations.png"))
    plt.close()

    # 2) LN1 input std(p1) across depth
    x = list(range(n_layer))
    y = [stats["ln_in_std_p1"].get(f"block_{i}.ln_1", float("nan")) for i in x]
    plt.figure(figsize=(12, 6))
    plt.plot(x, y, "o-")
    plt.xlabel("Block Index")
    plt.ylabel("LN1 input std (p1 over tokens)")
    plt.title("LN1 Input Std (p1) across Depth")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ln1_input_std_p1_depth.png"))
    plt.close()

    # 3) LN1 input zmax across depth
    y = [stats["ln_in_zmax_max"].get(f"block_{i}.ln_1", float("nan")) for i in x]
    plt.figure(figsize=(12, 6))
    plt.plot(x, y, "o-")
    plt.xlabel("Block Index")
    plt.ylabel("LN1 input zmax (max over run)")
    plt.title("LN1 Input z-score Max across Depth")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ln1_input_zmax_depth.png"))
    plt.close()


# =========================
# 报告：只输出验证猜想所必需的信息（txt）
#   猜想（精确定义）：
#     final_ln.out 的极端峰值 ≈ final_ln 输入 zmax_max × final_ln gamma_max
#     并且并非来自 std→0（eps 主导）塌缩
# =========================
def write_report(stats, model, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "activation_report.txt")

    # 取 final_ln 关键值
    std_p1 = stats["ln_in_std_p1"].get("final_ln", 0.0)
    std_min = stats["ln_in_std_min"].get("final_ln", 0.0)
    zmax = stats["ln_in_zmax_max"].get("final_ln", 0.0)
    out_max = stats["max_abs"].get("final_ln.out", 0.0)

    # gamma（直接读参数）
    gamma = model.transformer.ln_f.weight.detach().float().abs()
    gamma_mean = float(gamma.mean().item())
    gamma_max = float(gamma.max().item())

    pred = gamma_max * zmax
    sqrt_eps = float(np.sqrt(LN_EPS))

    # Top-10 最大激活（辅助定位）
    topk = sorted(stats["max_abs"].items(), key=lambda kv: kv[1], reverse=True)[:10]

    lines = []
    lines.append("=" * 88)
    lines.append("Minimal Verification Report: final_ln peak mechanism")
    lines.append("=" * 88)
    lines.append("")
    lines.append("[A] final_ln input statistics (pre-LN)")
    lines.append(f"LN_EPS={LN_EPS:.1e}, sqrt(eps)={sqrt_eps:.6f}")
    lines.append(f"final_ln ln_in_std_p1 = {std_p1:.6f}")
    lines.append(f"final_ln ln_in_std_min= {std_min:.6f}")
    lines.append(f"final_ln ln_in_zmax_max = {zmax:.2f}")
    lines.append("")
    lines.append("[B] final_ln gamma (|weight|)")
    lines.append(f"gamma_mean = {gamma_mean:.4f}")
    lines.append(f"gamma_max  = {gamma_max:.4f}")
    lines.append("")
    lines.append("[C] final_ln.out observed vs predicted upper-scale")
    lines.append(f"observed final_ln.out max|.| = {out_max:.2f}")
    lines.append(f"predicted gamma_max * zmax  = {pred:.2f}")
    lines.append("")
    lines.append("[D] Conclusion checks")
    lines.append(f"- Std collapse?  std_min < sqrt(eps)  => {std_min:.6f} < {sqrt_eps:.6f}  => {std_min < sqrt_eps}")
    lines.append(f"- Large-gamma & large-z? gamma_max>8 and zmax>20 => {gamma_max>8} and {zmax>20}")
    lines.append("")
    lines.append("[E] Top-10 modules by max|activation| (for sanity)")
    for k, v in topk:
        lines.append(f"{k:28}  {v:10.2f}")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[Saved] {report_path}")


# =========================
# Worker（多卡：只做 forward，聚合字典）
# =========================
def run_worker(rank, batches_shard, checkpoint_path, return_dict):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    model = load_model(checkpoint_path, device)

    stats = {
        "max_abs": defaultdict(float),
        "ln_in_std_p1": {},      # 只需最后一次即可（p1是稳定统计；max z 需要累积）
        "ln_in_std_min": {},
        "ln_in_zmax_max": defaultdict(float),
    }

    hooks = register_hooks(model, stats)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(batches_shard, desc=f"GPU{rank}",
                                               position=rank, leave=True,
                                               dynamic_ncols=True, unit="batch")):
            X = torch.tensor(batch, dtype=torch.long, device=device)
            _ = model(X)
            if (batch_idx + 1) % 50 == 0:
                torch.cuda.empty_cache()

    for h in hooks:
        h.remove()

    # defaultdict 不能直接跨进程传，转成普通 dict
    return_dict[rank] = {
        "max_abs": dict(stats["max_abs"]),
        "ln_in_std_p1": dict(stats["ln_in_std_p1"]),
        "ln_in_std_min": dict(stats["ln_in_std_min"]),
        "ln_in_zmax_max": dict(stats["ln_in_zmax_max"]),
    }


def merge_stats(return_dict, num_gpus):
    merged = {
        "max_abs": defaultdict(float),
        "ln_in_std_p1": {},
        "ln_in_std_min": {},
        "ln_in_zmax_max": defaultdict(float),
    }
    for r in range(num_gpus):
        s = return_dict[r]
        for k, v in s["max_abs"].items():
            merged["max_abs"][k] = max(merged["max_abs"][k], float(v))
        # p1/min：不同 shard 可能略不同，这里取 min 更“保守”（更容易发现塌缩）
        for k, v in s["ln_in_std_p1"].items():
            if k not in merged["ln_in_std_p1"]:
                merged["ln_in_std_p1"][k] = float(v)
            else:
                merged["ln_in_std_p1"][k] = min(merged["ln_in_std_p1"][k], float(v))
        for k, v in s["ln_in_std_min"].items():
            if k not in merged["ln_in_std_min"]:
                merged["ln_in_std_min"][k] = float(v)
            else:
                merged["ln_in_std_min"][k] = min(merged["ln_in_std_min"][k], float(v))
        for k, v in s["ln_in_zmax_max"].items():
            merged["ln_in_zmax_max"][k] = max(merged["ln_in_zmax_max"][k], float(v))
    return merged


# =========================
# 主函数
# =========================
def main():
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: {CHECKPOINT_PATH} not found."); return

    dataset_path = DATASET_PATH if os.path.exists(DATASET_PATH) else FALLBACK_BIN
    if not os.path.exists(dataset_path):
        print("错误：未找到数据集。"); return

    available = torch.cuda.device_count()
    num_gpus = min(NUM_GPUS or available, available)
    if num_gpus == 0:
        print("未检测到 GPU"); return

    ckpt_meta = torch.load(CHECKPOINT_PATH, map_location="cpu")
    gptconf = GPTConfig(**ckpt_meta["model_args"])
    block_size, n_layer = gptconf.block_size, gptconf.n_layer
    del ckpt_meta; gc.collect()

    print(f"GPUs={num_gpus} | bs={BATCH_SIZE}/gpu | bf16={USE_BF16} | block_size={block_size}")

    all_batches = load_all_batches(dataset_path, block_size, BATCH_SIZE, MAX_BATCHES)
    print(f"batches={len(all_batches)}  (each: {BATCH_SIZE}×{block_size})")

    shards = [all_batches[i::num_gpus] for i in range(num_gpus)]
    manager = mp.Manager()
    return_dict = manager.dict()

    if num_gpus == 1:
        run_worker(0, shards[0], CHECKPOINT_PATH, return_dict)
    else:
        ps = []
        for r in range(num_gpus):
            p = mp.Process(target=run_worker, args=(r, shards[r], CHECKPOINT_PATH, return_dict))
            p.start()
            ps.append(p)
        for p in ps:
            p.join()
            if p.exitcode != 0:
                print(f"警告：有进程异常退出 code={p.exitcode}")

    stats = merge_stats(return_dict, num_gpus)

    # 用 CPU 模型读 gamma（避免 bf16 影响统计）
    model_cpu = load_model(CHECKPOINT_PATH, "cpu")
    write_report(stats, model_cpu, OUTPUT_DIR)
    save_figures(stats, OUTPUT_DIR, n_layer)

    print(f"Done. Outputs in: {OUTPUT_DIR}/")
    print("  - activation_report.txt")
    print("  - max_activations.png")
    print("  - ln1_input_std_p1_depth.png")
    print("  - ln1_input_zmax_depth.png")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()