"""
GPT模型训练脚本。
This training script can be run both on a single gpu in debug mode,
and also in a larger training run with distributed data parallel (ddp).

支持单GPU调试模式和多GPU分布式数据并行（DDP）训练。

使用示例 Usage Examples:

单GPU训练 Single GPU:
$ python train.py --batch_size=32 --compile=False

4 GPU单节点DDP训练 DDP on 4 GPUs on 1 node:
$ torchrun --standalone --nproc_per_node=4 train.py

跨节点DDP训练 DDP on 4 GPUs across 2 nodes:
- 主节点（master）（假设IP为123.456.123.456）:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- 工作节点（worker）:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
(如果集群没有Infiniband互联，在命令前添加 NCCL_IB_DISABLE=1)
"""

# ============================== 导入依赖 ==============================
import os  # 操作系统接口，用于文件路径和环境变量
import time  # 时间模块，用于计时和计算训练速度
import math  # 数学模块，用于学习率调度的余弦计算
import pickle  # 序列化模块，用于加载元数据文件
from contextlib import nullcontext  # 空上下文管理器，用于条件性使用autocast

import numpy as np  # NumPy数值计算库，用于数据加载
import torch  # PyTorch深度学习框架
from torch.nn.parallel import DistributedDataParallel as DDP  # 分布式数据并行包装器
from torch.distributed import init_process_group, destroy_process_group  # 分布式进程组管理

from model import GPTConfig, GPT  # 导入自定义的GPT模型和配置类

# ============================== 默认配置参数 ==============================
# 这些默认值设计用于在OpenWebText上训练GPT-2 (124M)
# -----------------------------------------------------------------------------

# ===== 输入/输出配置 (I/O) =====
out_dir = 'out'  # 输出目录，保存检查点和日志
eval_interval = 2000  # 每隔多少迭代进行一次评估
log_interval = 1  # 每隔多少迭代打印一次日志
eval_iters = 200  # 评估时使用的迭代次数（用于估计准确的损失）
eval_only = False  # 如果为True，脚本在第一次评估后退出
always_save_checkpoint = True  # 如果为True，每次评估后都保存检查点
init_from = 'scratch'  # 初始化方式: 'scratch'=从头训练, 'resume'=恢复训练, 'gpt2*'=加载预训练权重

# ===== Weights & Biases日志配置 =====
wandb_log = False  # 默认禁用wandb日志
wandb_project = 'owt'  # wandb项目名称
wandb_run_name = 'gpt2'  # wandb运行名称

# ===== 数据配置 =====
dataset = 'openwebtext'  # 数据集名称，对应data/目录下的子目录
gradient_accumulation_steps = 5 * 8  # 梯度累积步数，用于模拟更大的batch size
batch_size = 12  # 微批量大小（每个GPU每步处理的样本数）
block_size = 1024  # 序列长度（上下文窗口大小）

# ===== 模型架构配置 =====
n_layer = 12  # Transformer层数
n_head = 12  # 注意力头数
n_embd = 768  # 嵌入维度
dropout = 0.0  # Dropout概率，预训练时通常为0，微调时可设为0.1+
bias = False  # 是否在LayerNorm和Linear中使用偏置

# ===== AdamW优化器配置 =====
learning_rate = 6e-4  # 最大学习率
max_iters = 600000  # 总训练迭代次数
weight_decay = 1e-1  # 权重衰减系数
beta1 = 0.9  # Adam的一阶动量系数
beta2 = 0.95  # Adam的二阶动量系数
grad_clip = 1.0  # 梯度裁剪阈值，设为0.0禁用

# ===== 学习率衰减配置 =====
decay_lr = True  # 是否使用学习率衰减
warmup_iters = 2000  # 预热步数
lr_decay_iters = 600000  # 学习率衰减持续的步数，通常等于max_iters（Chinchilla建议）
min_lr = 6e-5  # 最小学习率，通常是learning_rate/10（Chinchilla建议）

# ===== 分布式训练配置 =====
backend = 'nccl'  # 分布式后端: 'nccl'（GPU）, 'gloo'（CPU）等

# ===== 系统配置 =====
device = 'cuda'  # 设备: 'cpu', 'cuda', 'cuda:0', 'cuda:1', 或macOS上的'mps'
# 数据类型：优先使用bfloat16（如果支持），否则使用float16
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = True  # 是否使用PyTorch 2.0的torch.compile()加速

# -----------------------------------------------------------------------------
# ===== 配置处理 =====
# 收集所有配置变量的键（排除私有变量和非基本类型）
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
# 执行configurator.py以支持命令行参数和配置文件覆盖
exec(open('configurator.py').read())
# 将配置保存为字典，便于日志记录
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

# ============================== 初始化设置 ==============================

# ===== 分布式训练初始化 =====
# 检查是否为DDP运行（通过检查RANK环境变量）
ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    # DDP模式：初始化进程组
    init_process_group(backend=backend)  # 初始化分布式进程组
    ddp_rank = int(os.environ['RANK'])  # 全局进程排名
    ddp_local_rank = int(os.environ['LOCAL_RANK'])  # 本地（节点内）进程排名
    ddp_world_size = int(os.environ['WORLD_SIZE'])  # 总进程数
    device = f'cuda:{ddp_local_rank}'  # 分配对应的GPU
    torch.cuda.set_device(device)  # 设置当前进程的默认GPU
    master_process = ddp_rank == 0  # 只有主进程负责日志、保存检查点等
    seed_offset = ddp_rank  # 每个进程使用不同的随机种子偏移
    # 分布式训练时，每个进程处理1/world_size的梯度累积步数
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # 单GPU模式
    master_process = True  # 单进程即为主进程
    seed_offset = 0  # 无种子偏移
    ddp_world_size = 1  # 世界大小为1

# 计算每次迭代处理的token数量
# = 梯度累积步数 × 世界大小 × 批量大小 × 序列长度
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

# 创建输出目录（仅主进程）
if master_process:
    os.makedirs(out_dir, exist_ok=True)

# ===== 随机种子和硬件优化 =====
torch.manual_seed(1337 + seed_offset)  # 设置随机种子，每个进程略有不同
torch.backends.cuda.matmul.allow_tf32 = True  # 允许在矩阵乘法中使用TF32（更快但精度略低）
torch.backends.cudnn.allow_tf32 = True  # 允许在cuDNN中使用TF32

# ===== 混合精度上下文 =====
device_type = 'cuda' if 'cuda' in device else 'cpu'  # 判断设备类型
# 数据类型映射
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
# 创建自动混合精度上下文，CPU上使用空上下文
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# ============================== 数据加载 ==============================
# "穷人的数据加载器"：简单但高效的内存映射实现

data_dir = os.path.join('data', dataset)  # 数据目录路径

def get_batch(split):
    """
    获取一个批次的训练或验证数据。
    
    使用内存映射（memmap）高效读取大文件，每次调用重新创建memmap以避免内存泄漏。
    参考: https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    
    Args:
        split: 数据集划分，'train' 或 'val'
        
    Returns:
        x: 输入序列，形状 (batch_size, block_size)
        y: 目标序列（x右移一位），形状 (batch_size, block_size)
    """
    # 根据split选择数据文件
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    
    # 随机选择batch_size个起始位置
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # 从每个起始位置提取block_size个token作为输入
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    # 目标是输入右移一位（预测下一个token）
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    
    # 移动数据到设备
    if device_type == 'cuda':
        # 使用pin_memory和non_blocking实现异步数据传输
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# ============================== 训练状态初始化 ==============================
# 这些变量可能在恢复训练时被覆盖
iter_num = 0  # 当前迭代次数
best_val_loss = 1e9  # 最佳验证损失（用于保存最优模型）

# ===== 尝试从数据集获取词表大小 =====
meta_path = os.path.join(data_dir, 'meta.pkl')  # 元数据文件路径
meta_vocab_size = None
if os.path.exists(meta_path):
    # 如果存在元数据文件，读取词表大小
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# ============================== 模型初始化 ==============================
# 构建模型参数字典
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout)

if init_from == 'scratch':
    # ===== 从头训练：初始化新模型 =====
    print("Initializing a new model from scratch")
    # 确定词表大小
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    # 创建配置和模型
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    
elif init_from == 'resume':
    # ===== 恢复训练：从检查点加载 =====
    print(f"Resuming training from {out_dir}")
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')  # 检查点路径
    checkpoint = torch.load(ckpt_path, map_location=device)  # 加载检查点
    checkpoint_model_args = checkpoint['model_args']
    # 强制使用检查点中的架构参数（确保模型结构一致）
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # 创建模型
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    # 加载模型权重
    state_dict = checkpoint['model']
    # 处理可能的前缀问题（torch.compile可能添加'_orig_mod.'前缀）
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    # 恢复训练状态
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
    
elif init_from.startswith('gpt2'):
    # ===== 从GPT-2预训练权重初始化 =====
    print(f"Initializing from OpenAI GPT-2 weights: {init_from}")
    override_args = dict(dropout=dropout)  # 覆盖dropout设置
    model = GPT.from_pretrained(init_from, override_args)
    # 从创建的模型中读取配置参数，以便正确保存检查点
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)

# ===== 如果需要，裁剪模型的block_size =====
if block_size < model.config.block_size:
    model.crop_block_size(block_size)  # 执行模型手术
    model_args['block_size'] = block_size  # 更新配置以便检查点正确

# 将模型移动到指定设备
model.to(device)

# ============================== 优化器设置 ==============================
# 初始化梯度缩放器（用于float16混合精度训练）
# 如果不是float16，scaler是一个空操作
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# 配置优化器
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)

# 如果是恢复训练，加载优化器状态
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None  # 释放检查点占用的内存

# ============================== 模型编译 ==============================
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model  # 保存未优化的模型引用（用于DDP）
    model = torch.compile(model)  # PyTorch 2.0编译优化

# ============================== 分布式并行包装 ==============================
if ddp:
    # 将模型包装为DDP
    # device_ids指定使用的GPU
    model = DDP(model, device_ids=[ddp_local_rank])

# ============================== 评估函数 ==============================
@torch.no_grad()
def estimate_loss():
    """
    在训练集和验证集上估计损失。
    
    使用多个批次取平均，得到更准确的损失估计。
    
    Returns:
        out: 字典，包含 'train' 和 'val' 两个键的平均损失
    """
    out = {}
    model.eval()  # 设置为评估模式（禁用dropout等）
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)  # 存储每个批次的损失
        for k in range(eval_iters):
            X, Y = get_batch(split)  # 获取一个批次
            with ctx:  # 混合精度上下文
                logits, loss = model(X, Y)
            losses[k] = loss.item()  # 记录损失
        out[split] = losses.mean()  # 计算平均损失
    model.train()  # 恢复训练模式
    return out

# ============================== 学习率调度 ==============================
def get_lr(it):
    """
    带预热的余弦学习率调度。
    
    调度策略:
    1. 线性预热阶段（0到warmup_iters）
    2. 余弦退火阶段（warmup_iters到lr_decay_iters）
    3. 最小学习率阶段（lr_decay_iters之后）
    
    Args:
        it: 当前迭代次数
        
    Returns:
        当前学习率
    """
    # 阶段1: 线性预热
    if it < warmup_iters:
        # 从接近0线性增长到learning_rate
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 阶段3: 超过衰减阶段，返回最小学习率
    if it > lr_decay_iters:
        return min_lr
    # 阶段2: 余弦退火
    # 计算衰减进度（0到1）
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    # 余弦系数（从1衰减到0）
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    # 在min_lr和learning_rate之间插值
    return min_lr + coeff * (learning_rate - min_lr)

# ============================== Weights & Biases日志 ==============================
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# ============================== 主训练循环 ==============================
X, Y = get_batch('train')  # 获取第一个批次
t0 = time.time()  # 记录开始时间
local_iter_num = 0  # 本进程的迭代计数
raw_model = model.module if ddp else model  # 解包DDP包装器（如果有）
running_mfu = -1.0  # 运行中的MFU（模型浮点运算利用率）

while True:
    # ===== 学习率调度 =====
    # 根据当前迭代次数计算并设置学习率
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # ===== 定期评估和保存检查点 =====
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()  # 评估损失
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        
        # 记录到wandb
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu*100,  # 转换为百分比
            })
        
        # 保存检查点（如果验证损失改善或always_save_checkpoint=True）
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:  # 不在第0步保存（模型还未训练）
                checkpoint = {
                    'model': raw_model.state_dict(),  # 模型权重
                    'optimizer': optimizer.state_dict(),  # 优化器状态
                    'model_args': model_args,  # 模型配置参数
                    'iter_num': iter_num,  # 当前迭代次数
                    'best_val_loss': best_val_loss,  # 最佳验证损失
                    'config': config,  # 训练配置
                }
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    
    # 如果只评估，在第一次评估后退出
    if iter_num == 0 and eval_only:
        break

    # ===== 前向-反向传播（带梯度累积）=====
    for micro_step in range(gradient_accumulation_steps):
        # DDP模式：只在最后一个micro_step同步梯度
        if ddp:
            # 这等同于使用model.no_sync()上下文管理器
            # 但更简洁：直接设置内部变量
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        
        # 前向传播（在混合精度上下文中）
        with ctx:
            logits, loss = model(X, Y)
            # 缩放损失以考虑梯度累积（累积的梯度需要平均）
            loss = loss / gradient_accumulation_steps
        
        # 异步预取下一个批次（GPU计算时CPU并行加载数据）
        X, Y = get_batch('train')
        
        # 反向传播（如果是float16，使用梯度缩放）
        scaler.scale(loss).backward()
    
    # ===== 梯度处理和优化器步进 =====
    # 梯度裁剪（防止梯度爆炸）
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)  # 取消缩放以便裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    
    # 执行优化器步进
    scaler.step(optimizer)
    scaler.update()
    
    # 清除梯度（set_to_none=True比zero_grad()更高效）
    optimizer.zero_grad(set_to_none=True)

    # ===== 日志记录 =====
    t1 = time.time()
    dt = t1 - t0  # 本次迭代耗时
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # 获取损失值（注意这是一个CPU-GPU同步点）
        # 乘回gradient_accumulation_steps以得到真实的损失值
        lossf = loss.item() * gradient_accumulation_steps
        # 计算MFU（让训练稳定几步后再计算）
        if local_iter_num >= 5:
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
    
    # 更新迭代计数
    iter_num += 1
    local_iter_num += 1

    # ===== 终止条件 =====
    if iter_num > max_iters:
        break

# ============================== 清理 ==============================
if ddp:
    # 销毁分布式进程组
    destroy_process_group()