"""
字符级Shakespeare数据集准备脚本。
Prepare the Shakespeare dataset for character-level language modeling.

与BPE编码不同，这里使用字符级编码：
直接将每个字符映射到一个整数ID，而不是使用GPT-2的BPE分词。

输出文件:
- train.bin: 训练集token ID
- val.bin: 验证集token ID  
- meta.pkl: 编码器/解码器和相关元信息
"""

# ============================== 导入依赖 ==============================
import os  # 操作系统接口，用于文件路径操作
import pickle  # 序列化模块，用于保存元数据
import requests  # HTTP库，用于下载数据
import numpy as np  # NumPy数值计算库

# ============================== 下载数据集 ==============================
# 数据文件路径（与脚本同目录）
input_file_path = os.path.join(os.path.dirname(__file__), 'input.txt')

# 如果数据文件不存在，从GitHub下载
if not os.path.exists(input_file_path):
    # 数据源：Karpathy的char-rnn项目中的tiny shakespeare数据集
    data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    # 下载并保存
    with open(input_file_path, 'w') as f:
        f.write(requests.get(data_url).text)

# ============================== 读取数据 ==============================
# 读取完整文本
with open(input_file_path, 'r') as f:
    data = f.read()

# 打印数据集字符数
print(f"length of dataset in characters: {len(data):,}")

# ============================== 构建字符词表 ==============================
# 获取文本中所有唯一字符并排序
chars = sorted(list(set(data)))
# 词表大小 = 唯一字符数
vocab_size = len(chars)

# 打印词表信息
print("all the unique characters:", ''.join(chars))
print(f"vocab size: {vocab_size:,}")

# ===== 创建字符-整数映射 =====
# stoi: string to integer（字符到ID的映射）
stoi = { ch:i for i,ch in enumerate(chars) }
# itos: integer to string（ID到字符的映射）
itos = { i:ch for i,ch in enumerate(chars) }

# ===== 定义编码和解码函数 =====
def encode(s):
    """
    编码器：将字符串转换为整数列表。
    
    Args:
        s: 输入字符串
        
    Returns:
        整数ID列表
    """
    return [stoi[c] for c in s]

def decode(l):
    """
    解码器：将整数列表转换回字符串。
    
    Args:
        l: 整数ID列表
        
    Returns:
        解码后的字符串
    """
    return ''.join([itos[i] for i in l])

# ============================== 创建训练/验证分割 ==============================
# 使用90%的数据作为训练集，10%作为验证集
n = len(data)
train_data = data[:int(n*0.9)]  # 前90%作为训练集
val_data = data[int(n*0.9):]     # 后10%作为验证集

# ===== 对训练集和验证集进行编码 =====
train_ids = encode(train_data)  # 训练集token ID列表
val_ids = encode(val_data)       # 验证集token ID列表

# 打印统计信息
print(f"train has {len(train_ids):,} tokens")
print(f"val has {len(val_ids):,} tokens")

# ============================== 导出为二进制文件 ==============================
# 转换为NumPy数组并保存
# 使用uint16类型（词表大小65 << 65536，绰绰有余）
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)

# 保存到二进制文件
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

# ============================== 保存元数据 ==============================
# 保存编码器/解码器信息，便于后续编码和解码
meta = {
    'vocab_size': vocab_size,  # 词表大小
    'itos': itos,               # ID到字符的映射
    'stoi': stoi,               # 字符到ID的映射
}

# 使用pickle序列化保存
with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)

# ============================== 运行输出示例 ==============================
# length of dataset in characters:  1115394
# all the unique characters:
#  !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
# vocab size: 65
# train has 1003854 tokens
# val has 111540 tokens