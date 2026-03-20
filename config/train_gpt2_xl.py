# config for training GPT-2 XL (1558M) on 1 node of 8X A100 80GB
# launch as the following (e.g. in a screen session):
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2_xl.py

# GPT-2 XL architecture
n_layer = 48
n_head  = 25
n_embd  = 1600

# output directory
out_dir = 'out-gpt2-xl'

wandb_log = False
wandb_project = 'owt'
wandb_run_name = 'gpt2-xl-1558M'

# these make the total batch size be ~0.33M
# 8 batch size * 1024 block size * 5 gradaccum * 8 GPUs = 327,680
batch_size = 8
block_size = 1024
gradient_accumulation_steps = 5 * 8

# total tokens: 8 * 1024 * 40 * 305000 = 99,942,400,000 ≈ 100B
max_iters = 305000
lr_decay_iters = 305000

# eval stuff
eval_interval = 1000
eval_iters = 200
log_interval = 10

# weight decay
weight_decay = 1e-1
