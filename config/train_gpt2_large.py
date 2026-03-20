# config for training GPT-2 Large (774M) on 1 node of 8X A100 80GB
# launch as the following (e.g. in a screen session):
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2_large.py

# GPT-2 Large architecture
n_layer = 36
n_head  = 20
n_embd  = 1280

# output directory
out_dir = 'out-gpt2-large'

wandb_log = False
wandb_project = 'owt'
wandb_run_name = 'gpt2-large-774M'

# these make the total batch size be ~0.65M
# 16 batch size * 1024 block size * 5 gradaccum * 8 GPUs = 655,360
batch_size = 16
block_size = 1024
gradient_accumulation_steps = 5 * 8

# total tokens: 16 * 1024 * 40 * 76000 = 49,807,360,000 ≈ 50B
max_iters = 76000
lr_decay_iters = 76000

# eval stuff
eval_interval = 1000
eval_iters = 200
log_interval = 10

# weight decay
weight_decay = 1e-1
