"""
性能基准测试脚本。
A much shorter version of train.py for benchmarking

这是train.py的精简版本，专门用于测量模型的训练性能。
可以使用PyTorch Profiler进行详细分析，或进行简单的时间基准测试。
"""

# ============================== 导入依赖 ==============================
import os  # 操作系统接口，用于文件路径
from contextlib import nullcontext  # 空上下文管理器，用于条件性使用autocast
import numpy as np  # NumPy数值计算库，用于数据加载
import time  # 时间模块，用于性能计时
import torch  # PyTorch深度学习框架
from model import GPTConfig, GPT  # 导入自定义的GPT模型和配置类

# ============================== 配置参数 ==============================
# -----------------------------------------------------------------------------
# 基准测试配置

# ===== 数据和模型配置 =====
batch_size = 12  # 批量大小
block_size = 1024  # 序列长度（上下文窗口大小）
bias = False  # 是否在模型中使用偏置

# ===== 数据源配置 =====
real_data = True  # True=使用真实数据，False=使用随机生成的假数据

# ===== 系统配置 =====
seed = 1337  # 随机种子
device = 'cuda'  # 设备: 'cpu', 'cuda', 'cuda:0', 'cuda:1'等
# 数据类型：优先使用bfloat16，否则使用float16
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = True  # 是否使用PyTorch 2.0编译加速
profile = False  # True=使用PyTorch Profiler，False=简单时间基准测试

# 执行configurator.py以支持命令行参数覆盖
exec(open('configurator.py').read())
# -----------------------------------------------------------------------------

# ============================== 初始化设置 ==============================
# 设置随机种子
torch.manual_seed(seed)  # PyTorch CPU随机种子
torch.cuda.manual_seed(seed)  # PyTorch CUDA随机种子

# 启用TF32加速
torch.backends.cuda.matmul.allow_tf32 = True  # 允许在矩阵乘法中使用TF32
torch.backends.cudnn.allow_tf32 = True  # 允许在cuDNN中使用TF32

# 判断设备类型并设置混合精度上下文
device_type = 'cuda' if 'cuda' in device else 'cpu'
# 数据类型映射
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
# 创建自动混合精度上下文
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# ============================== 数据加载初始化 ==============================
if real_data:
    # ===== 使用真实数据（OpenWebText）=====
    dataset = 'openwebtext'  # 数据集名称
    data_dir = os.path.join('data', dataset)  # 数据目录
    # 使用内存映射加载训练数据
    train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    
    def get_batch(split):
        """
        获取一个批次的数据。
        
        注意：在基准测试中忽略split参数，始终使用训练数据。
        
        Args:
            split: 数据划分（在基准测试中被忽略）
            
        Returns:
            x: 输入序列，形状 (batch_size, block_size)
            y: 目标序列，形状 (batch_size, block_size)
        """
        data = train_data  # 忽略split参数，始终使用训练数据
        # 随机选择batch_size个起始位置
        ix = torch.randint(len(data) - block_size, (batch_size,))
        # 提取输入序列
        x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
        # 目标是输入右移一位
        y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
        # 使用pin_memory和异步传输
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x, y
else:
    # ===== 使用随机假数据 =====
    # 生成固定的随机数据（不关心数据加载开销）
    x = torch.randint(50304, (batch_size, block_size), device=device)  # 随机输入
    y = torch.randint(50304, (batch_size, block_size), device=device)  # 随机目标
    # get_batch返回固定数据
    get_batch = lambda split: (x, y)

# ============================== 模型初始化 ==============================
# 创建GPT-2 (124M)配置
gptconf = GPTConfig(
    block_size = block_size,  # 上下文窗口大小
    n_layer = 12,  # Transformer层数
    n_head = 12,   # 注意力头数
    n_embd = 768,  # 嵌入维度
    dropout = 0,   # 基准测试时禁用dropout（确保确定性）
    bias = bias,   # 是否使用偏置
)
model = GPT(gptconf)  # 创建模型
model.to(device)  # 移动到设备

# ===== 配置优化器 =====
optimizer = model.configure_optimizers(
    weight_decay=1e-2,  # 权重衰减
    learning_rate=1e-4,  # 学习率
    betas=(0.9, 0.95),  # Adam动量参数
    device_type=device_type
)

# ===== 模型编译（可选）=====
if compile:
    print("Compiling model...")
    model = torch.compile(model)  # PyTorch 2.0编译优化

# ============================== 基准测试执行 ==============================
if profile:
    # ===== 使用PyTorch Profiler进行详细性能分析 =====
    # Profiler文档:
    # - 教程: https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html
    # - API: https://pytorch.org/docs/stable/profiler.html#torch.profiler.profile
    
    wait, warmup, active = 5, 5, 5  # Profiler调度参数
    num_steps = wait + warmup + active  # 总步数 = 等待 + 预热 + 活跃记录
    
    # 创建Profiler上下文
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,   # 记录CPU活动
            torch.profiler.ProfilerActivity.CUDA   # 记录CUDA活动
        ],
        # 调度配置：等待wait步，预热warmup步，活跃记录active步
        schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
        # Profiler输出处理器：将trace保存到TensorBoard日志目录
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./bench_log'),
        record_shapes=False,  # 不记录张量形状（减少开销）
        profile_memory=False,  # 不分析内存使用
        with_stack=False,  # 不记录调用栈（减少开销）
        with_flops=True,  # 记录FLOPS
        with_modules=False,  # 不记录模块信息（仅适用于TorchScript模型）
    ) as prof:
        # 获取第一个批次
        X, Y = get_batch('train')
        
        # 执行训练循环
        for k in range(num_steps):
            # 前向传播
            with ctx:
                logits, loss = model(X, Y)
            # 预取下一个批次
            X, Y = get_batch('train')
            # 清零梯度
            optimizer.zero_grad(set_to_none=True)
            # 反向传播
            loss.backward()
            # 优化器步进
            optimizer.step()
            # 打印损失
            lossf = loss.item()
            print(f"{k}/{num_steps} loss: {lossf:.4f}")
            
            # 通知Profiler完成一步（必须在每步结束时调用）
            prof.step()

else:
    # ===== 简单时间基准测试 =====
    # 确保所有CUDA操作完成再计时
    torch.cuda.synchronize()
    
    # 两阶段基准测试：第一阶段预热，第二阶段正式测量
    for stage, num_steps in enumerate([10, 20]):
        t0 = time.time()  # 记录开始时间
        X, Y = get_batch('train')  # 获取第一个批次
        
        # 执行训练循环
        for k in range(num_steps):
            # 前向传播
            with ctx:
                logits, loss = model(X, Y)
            # 预取下一个批次
            X, Y = get_batch('train')
            # 清零梯度
            optimizer.zero_grad(set_to_none=True)
            # 反向传播
            loss.backward()
            # 优化器步进
            optimizer.step()
            # 打印损失
            lossf = loss.item()
            print(f"{k}/{num_steps} loss: {lossf:.4f}")
        
        # 确保所有CUDA操作完成
        torch.cuda.synchronize()
        t1 = time.time()  # 记录结束时间
        dt = t1 - t0  # 总耗时
        
        # 计算并打印MFU（仅在第二阶段/正式测量时）
        mfu = model.estimate_mfu(batch_size * 1 * num_steps, dt)
        if stage == 1:  # 第二阶段（正式测量）
            print(f"time per iteration: {dt/num_steps*1000:.4f}ms, MFU: {mfu*100:.2f}%")