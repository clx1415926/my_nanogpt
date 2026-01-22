# ============================== GPT-2训练配置 ==============================
# 在8×A100 40GB单节点上训练GPT-2 (124M)，可达到约2.85的优秀损失值
# config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB

# 启动命令（建议在screen会话中运行，训练约需5天）:
# launch as the following (e.g. in a screen session) and wait ~5 days:
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py

# ===== Weights & Biases日志配置 =====
wandb_log = True  # 启用wandb日志记录
wandb_project = 'owt'  # wandb项目名称：OpenWebText
wandb_run_name = 'gpt2-124M'  # wandb运行名称：GPT-2 124M参数模型

# ===== 批量大小配置 =====
# 总批量大小约为0.5M tokens
# 计算: 12 batch_size × 1024 block_size × 5 gradaccum × 8 GPUs = 491,520 tokens
batch_size = 12  # 每个GPU的微批量大小
block_size = 1024  # 序列长度
gradient_accumulation_steps = 5 * 8  # 梯度累积步数（模拟更大batch）

# ===== 训练总量配置 =====
# 总token数约为300B（3000亿）
max_iters = 600000  # 总训练迭代次数
lr_decay_iters = 600000  # 学习率衰减持续的步数

# ===== 评估配置 =====
eval_interval = 1000  # 每1000步评估一次
eval_iters = 200  # 每次评估使用200个批次
log_interval = 10  # 每10步打印一次日志

# ===== 正则化配置 =====
weight_decay = 1e-1  # 权重衰减系数