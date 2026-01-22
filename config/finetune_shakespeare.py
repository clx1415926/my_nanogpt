# ============================== Shakespeare微调配置 ==============================
# 在Shakespeare数据集上微调预训练的GPT-2 XL模型
# Finetune a pretrained GPT-2 XL model on Shakespeare dataset

import time  # 导入时间模块，用于生成唯一的运行名称

# ===== 输出配置 =====
out_dir = 'out-shakespeare'  # 输出目录
eval_interval = 5  # 评估间隔（频繁评估，因为训练很快）
eval_iters = 40  # 每次评估的迭代次数

# ===== Weights & Biases配置 =====
wandb_log = False  # 默认禁用，可根据需要启用
wandb_project = 'shakespeare'  # wandb项目名称
wandb_run_name = 'ft-' + str(time.time())  # 运行名称：ft-时间戳（确保唯一性）

# ===== 数据和模型初始化配置 =====
dataset = 'shakespeare'  # 数据集：Shakespeare（BPE编码）
init_from = 'gpt2-xl'  # 从GPT-2 XL（最大的GPT-2模型，1.5B参数）初始化

# ===== 检查点配置 =====
# 只在验证损失改善时保存检查点
always_save_checkpoint = False

# ===== 批量配置 =====
# 每次迭代的样本数计算:
# 1 batch_size × 32 grad_accum × 1024 tokens = 32,768 tokens/iter
# Shakespeare数据集有301,966个tokens，所以1个epoch ≈ 9.2次迭代
batch_size = 1  # 微批量大小（显存限制，GPT-2 XL很大）
gradient_accumulation_steps = 32  # 梯度累积步数（模拟batch_size=32）
max_iters = 20  # 总迭代次数（约2个epoch）

# ===== 学习率配置 =====
# 微调使用固定的小学习率（不衰减）
learning_rate = 3e-5  # 学习率（微调时使用较小的学习率）
decay_lr = False  # 禁用学习率衰减（微调时保持恒定学习率）