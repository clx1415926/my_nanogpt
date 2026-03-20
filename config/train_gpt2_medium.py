# config for training GPT-2 Medium (350M) on 1 node of 8X A100 80GB
# launch as the following (e.g. in a screen session):
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2_medium.py

# GPT-2 Medium architecture
n_layer = 24
n_head  = 16
n_embd  = 1024

# output directory (separate from 124M)
out_dir = 'out-gpt2-medium'

wandb_log = False
wandb_project = 'owt'
wandb_run_name = 'gpt2-medium-350M'

# these make the total batch size be ~1.6M
# 40 batch size * 1024 block size * 5 gradaccum * 8 GPUs = 1,638,400
batch_size = 40
block_size = 1024
gradient_accumulation_steps = 5 * 8

# total tokens: 40 * 1024 * 40 * 15000 = 24,576,000,000 ≈ 25B
max_iters = 15000
lr_decay_iters = 15000

# eval stuff
eval_interval = 1000
eval_iters = 200
log_interval = 10

# weight decay
weight_decay = 1e-1
