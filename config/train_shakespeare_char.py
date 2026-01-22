# ============================== 字符级Shakespeare训练配置 ==============================
# 训练一个小型的字符级Shakespeare语言模型
# train a miniature character-level shakespeare model

# 适合在MacBook等普通设备上调试和测试
# good for debugging and playing on macbooks and such

# ===== 输出配置 =====
out_dir = 'out-shakespeare-char'  # 输出目录（与其他实验分开）
eval_interval = 250  # 评估间隔（频繁评估，因为会很快过拟合）
eval_iters = 200  # 每次评估的迭代次数
log_interval = 10  # 日志打印间隔（不要打印太频繁）

# ===== 检查点配置 =====
# 在这个小数据集上容易过拟合，所以只在验证损失改善时保存
always_save_checkpoint = False  # 只在验证损失改善时保存

# ===== Weights & Biases配置 =====
wandb_log = False  # 默认禁用，可通过命令行启用
wandb_project = 'shakespeare-char'  # wandb项目名称
wandb_run_name = 'mini-gpt'  # wandb运行名称

# ===== 数据配置 =====
dataset = 'shakespeare_char'  # 数据集：字符级Shakespeare
gradient_accumulation_steps = 1  # 不使用梯度累积（数据集小，不需要）
batch_size = 64  # 批量大小
block_size = 256  # 上下文长度：最多256个字符

# ===== 模型架构配置（迷你GPT）=====
# baby GPT model :)
n_layer = 6  # 6层Transformer
n_head = 6  # 6个注意力头
n_embd = 384  # 384维嵌入
dropout = 0.2  # 20% dropout（小数据集需要更强正则化）

# ===== 优化器配置 =====
learning_rate = 1e-3  # 学习率（小网络可以用更高的学习率）
max_iters = 5000  # 总训练步数
lr_decay_iters = 5000  # 学习率衰减步数（通常等于max_iters）
min_lr = 1e-4  # 最小学习率（通常是learning_rate/10）
beta2 = 0.99  # Adam的beta2（略高，因为每步token数少）

# ===== 预热配置 =====
warmup_iters = 100  # 预热步数（可能不是必需的）

# ===== MacBook专用配置（如需要请取消注释）=====
# on macbook also add
# device = 'cpu'  # 在CPU上运行
# compile = False  # 不使用torch.compile