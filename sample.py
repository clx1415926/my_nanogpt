"""
从训练好的模型生成文本样本。
Sample from a trained model

这个脚本用于从训练好的GPT模型生成文本。
支持从本地检查点恢复或直接使用GPT-2预训练模型。
"""

# ============================== 导入依赖 ==============================
import os  # 操作系统接口，用于文件路径操作
import pickle  # 序列化模块，用于加载编码器元数据
from contextlib import nullcontext  # 空上下文管理器，用于条件性使用autocast
import torch  # PyTorch深度学习框架
import tiktoken  # OpenAI的BPE分词器库（用于GPT-2编码）
from model import GPTConfig, GPT  # 导入自定义的GPT模型和配置类

# ============================== 配置参数 ==============================
# -----------------------------------------------------------------------------
# 以下参数可以通过命令行或配置文件覆盖

# ===== 模型加载配置 =====
init_from = 'resume'  # 初始化方式: 'resume'（从检查点加载）或GPT-2变体名（如'gpt2-xl'）
out_dir = 'out'  # 检查点目录，仅当init_from='resume'时使用

# ===== 生成配置 =====
start = "\n"  # 生成的起始文本（prompt）
                # 可以是普通文本，如 "\n" 或 "<|endoftext|>"
                # 也可以指定文件，格式为 "FILE:prompt.txt"
num_samples = 10  # 要生成的样本数量
max_new_tokens = 500  # 每个样本生成的最大token数量
temperature = 0.8  # 采样温度: 1.0=不变, <1.0=更确定, >1.0=更随机
top_k = 200  # Top-k采样: 只保留概率最高的k个token

# ===== 系统配置 =====
seed = 1337  # 随机种子，确保结果可复现
device = 'cuda'  # 设备: 'cpu', 'cuda', 'cuda:0', 'cuda:1'等
# 数据类型：优先使用bfloat16，否则使用float16
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = False  # 是否使用PyTorch 2.0编译（生成时通常不需要）

# 执行configurator.py以支持命令行参数覆盖
exec(open('configurator.py').read())
# -----------------------------------------------------------------------------

# ============================== 初始化设置 ==============================
# 设置随机种子（确保生成结果可复现）
torch.manual_seed(seed)  # PyTorch CPU随机种子
torch.cuda.manual_seed(seed)  # PyTorch CUDA随机种子

# 启用TF32加速（在支持的硬件上）
torch.backends.cuda.matmul.allow_tf32 = True  # 允许在矩阵乘法中使用TF32
torch.backends.cudnn.allow_tf32 = True  # 允许在cuDNN中使用TF32

# 判断设备类型并设置混合精度上下文
device_type = 'cuda' if 'cuda' in device else 'cpu'
# 数据类型映射
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
# 创建自动混合精度上下文（CPU上使用空上下文）
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# ============================== 模型加载 ==============================
if init_from == 'resume':
    # ===== 从本地检查点加载模型 =====
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')  # 检查点文件路径
    checkpoint = torch.load(ckpt_path, map_location=device)  # 加载检查点到指定设备
    # 从检查点中恢复模型配置
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)  # 创建模型实例
    # 加载模型权重
    state_dict = checkpoint['model']
    # 处理torch.compile可能添加的前缀
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)  # 加载状态字典
elif init_from.startswith('gpt2'):
    # ===== 从GPT-2预训练权重加载 =====
    # 直接使用Hugging Face的预训练模型
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))  # 推理时dropout设为0

# ===== 准备模型进行推理 =====
model.eval()  # 设置为评估模式（禁用dropout等）
model.to(device)  # 移动模型到指定设备
if compile:
    model = torch.compile(model)  # 可选: PyTorch 2.0编译优化

# ============================== 编码器/解码器设置 ==============================
# 尝试从数据集目录加载自定义编码器
load_meta = False
if init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']:
    # 旧版检查点可能没有这些字段
    meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
    load_meta = os.path.exists(meta_path)

if load_meta:
    # ===== 使用自定义编码器（如字符级模型）=====
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    # 加载字符到索引和索引到字符的映射
    # TODO: 使这个更通用，支持任意编码器/解码器方案
    stoi, itos = meta['stoi'], meta['itos']
    # 定义编码函数：字符串 -> token索引列表
    encode = lambda s: [stoi[c] for c in s]
    # 定义解码函数：token索引列表 -> 字符串
    decode = lambda l: ''.join([itos[i] for i in l])
else:
    # ===== 使用GPT-2的BPE编码器（默认）=====
    print("No meta.pkl found, assuming GPT-2 encodings...")
    enc = tiktoken.get_encoding("gpt2")  # 获取GPT-2编码器
    # 编码函数，允许特殊token <|endoftext|>
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    # 解码函数
    decode = lambda l: enc.decode(l)

# ============================== 准备起始prompt ==============================
if start.startswith('FILE:'):
    # 如果start以"FILE:"开头，从文件读取prompt
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()

# 编码起始文本为token索引
start_ids = encode(start)
# 转换为PyTorch张量，形状为 (1, T)，即batch_size=1
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

# ============================== 文本生成 ==============================
with torch.no_grad():  # 推理时不需要计算梯度
    with ctx:  # 混合精度上下文
        for k in range(num_samples):  # 生成num_samples个样本
            # 调用模型的generate方法进行自回归生成
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
            # 解码生成的token序列为文本并打印
            print(decode(y[0].tolist()))
            # 打印分隔符
            print('---------------')