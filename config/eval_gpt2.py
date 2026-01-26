# ============================== GPT-2 Base评估配置 ==============================
# 评估基础版GPT-2模型
# evaluate the base gpt2

# 模型架构参数（仅供参考，实际从预训练权重推断）
# n_layer=12, n_head=12, n_embd=768
# 124M参数 (124M parameters)

# ===== 评估配置 =====
batch_size = 8  # 批量大小，较小以适应显存
eval_iters = 500  # 评估迭代次数，使用更多迭代以获得准确的损失估计
eval_only = True  # 仅评估模式，不进行训练
wandb_log = False  # 禁用wandb日志
init_from = 'gpt2'  # 从OpenAI的GPT-2 base模型初始化