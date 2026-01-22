# ============================== Shakespeare数据准备脚本（BPE编码）==============================
# 下载并处理tiny shakespeare数据集，使用GPT-2的BPE分词器进行编码
# Prepare the Shakespeare dataset using GPT-2 BPE tokenization

# ============================== 导入依赖 ==============================
import os  # 操作系统接口，用于文件路径操作
import requests  # HTTP库，用于下载数据
import tiktoken  # OpenAI的BPE分词器库
import numpy as np  # NumPy数值计算库

# ============================== 下载数据集 ==============================
# 数据文件路径（与脚本同目录）
input_file_path = os.path.join(os.path.dirname(__file__), 'input.txt')

# 如果数据文件不存在，从GitHub下载
if not os.path.exists(input_file_path):
    # 数据源：Karpathy的char-rnn项目中的tiny shakespeare数据集
    data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    # 下载并保存
    with open(input_file_path, 'w', encoding='utf-8') as f:
        f.write(requests.get(data_url).text)

# ============================== 读取数据 ==============================
# 读取完整文本
with open(input_file_path, 'r', encoding='utf-8') as f:
    data = f.read()

# 计算文本长度
n = len(data)

# ===== 划分训练集和验证集 =====
# 使用90%的数据作为训练集，10%作为验证集
train_data = data[:int(n*0.9)]  # 前90%
val_data = data[int(n*0.9):]     # 后10%

# ============================== BPE编码 ==============================
# 使用GPT-2的BPE分词器进行编码
enc = tiktoken.get_encoding("gpt2")

# 对训练集和验证集进行编码
# encode_ordinary忽略特殊token，只编码普通文本
train_ids = enc.encode_ordinary(train_data)  # 训练集token列表
val_ids = enc.encode_ordinary(val_data)       # 验证集token列表

# 打印统计信息
print(f"train has {len(train_ids):,} tokens")  # 训练集token数
print(f"val has {len(val_ids):,} tokens")       # 验证集token数

# ============================== 导出为二进制文件 ==============================
# 转换为NumPy数组并保存
# 使用uint16类型（词表大小50256 < 65536）
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)

# 保存到二进制文件
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

# ===== 数据统计 =====
# train.bin 包含 301,966 个tokens
# val.bin 包含 36,059 个tokens