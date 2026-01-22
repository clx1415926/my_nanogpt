# ============================== OpenWebText数据准备脚本 ==============================
# 将OpenWebText数据集处理并保存为二进制文件，用于训练
# saves the openwebtext dataset to a binary file for training.

# 参考资料:
# following was helpful:
# https://github.com/HazyResearch/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py

# ============================== 导入依赖 ==============================
import os  # 操作系统接口，用于文件路径操作
from tqdm import tqdm  # 进度条库，用于显示处理进度
import numpy as np  # NumPy数值计算库，用于数组操作
import tiktoken  # OpenAI的BPE分词器库
from datasets import load_dataset  # Hugging Face datasets库，用于加载数据集

# ============================== 并行处理配置 ==============================
# .map()调用中使用的worker数量
# 建议使用CPU核心数的一半左右
num_proc = 8

# load_dataset()调用中使用的worker数量
# 可能与num_proc不同，因为还受网络速度影响
# 通常比1大会更好
num_proc_load_dataset = num_proc

# ============================== 分词器初始化 ==============================
# 使用GPT-2的BPE编码器
enc = tiktoken.get_encoding("gpt2")

# ============================== 主处理流程 ==============================
if __name__ == '__main__':
    # ===== 加载数据集 =====
    # OpenWebText数据集约占54GB的Hugging Face缓存空间
    # 包含约800万文档（8,013,769个）
    dataset = load_dataset("openwebtext", num_proc=num_proc_load_dataset)

    # ===== 创建训练/验证分割 =====
    # OpenWebText默认只有'train'分割，需要手动创建验证集
    # 使用0.05%的数据作为验证集
    split_dataset = dataset["train"].train_test_split(test_size=0.0005, seed=2357, shuffle=True)
    split_dataset['val'] = split_dataset.pop('test')  # 将'test'重命名为'val'

    # 分割后的数据集结构:
    # >>> split_dataset
    # DatasetDict({
    #     train: Dataset({
    #         features: ['text'],
    #         num_rows: 8009762      # 约800万训练样本
    #     })
    #     val: Dataset({
    #         features: ['text'],
    #         num_rows: 4007         # 约4000验证样本
    #     })
    # })

    # ===== 定义分词函数 =====
    def process(example):
        """
        对单个文本样本进行分词处理。
        
        Args:
            example: 包含'text'字段的字典
            
        Returns:
            包含'ids'（token列表）和'len'（token数量）的字典
        """
        # 使用encode_ordinary进行编码，忽略任何特殊token
        ids = enc.encode_ordinary(example['text'])
        # 添加文本结束符（end of text token），GPT-2中是50256
        # 注意：作者认为eot应该在文本开头而不是结尾...但它叫"eot"
        ids.append(enc.eot_token)
        out = {'ids': ids, 'len': len(ids)}
        return out

    # ===== 对数据集进行分词 =====
    # 使用map函数并行处理
    tokenized = split_dataset.map(
        process,  # 处理函数
        remove_columns=['text'],  # 移除原始文本列（节省内存）
        desc="tokenizing the splits",  # 进度条描述
        num_proc=num_proc,  # 并行worker数量
    )

    # ===== 将token序列写入二进制文件 =====
    # 将所有token连接成一个大数组，便于训练时随机采样
    for split, dset in tokenized.items():
        # 计算总token数（使用uint64避免溢出）
        arr_len = np.sum(dset['len'], dtype=np.uint64)
        # 输出文件路径
        filename = os.path.join(os.path.dirname(__file__), f'{split}.bin')
        # 使用uint16存储（因为词表大小50256 < 2^16 = 65536）
        dtype = np.uint16
        # 创建内存映射文件
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
        # 分批写入（避免内存溢出）
        total_batches = 1024

        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
            # 将数据集分片，获取当前批次
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            # 连接批次中所有样本的token
            arr_batch = np.concatenate(batch['ids'])
            # 写入内存映射文件
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        # 确保数据写入磁盘
        arr.flush()

    # ===== 数据统计 =====
    # train.bin约17GB，val.bin约8.5MB
    # 训练集约90亿tokens (9,035,582,198)
    # 验证集约400万tokens (4,434,897)

    # ===== 读取示例 =====
    # 之后可以这样读取二进制文件:
    # m = np.memmap('train.bin', dtype=np.uint16, mode='r')