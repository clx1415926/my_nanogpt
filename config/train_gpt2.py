# config for training GPT-2 (124M) on 1 node of 8X A100 40GB
# launch as the following (e.g. in a screen session):
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py

wandb_log = False
wandb_project = 'owt'
wandb_run_name='gpt2-124M'

# these make the total batch size be ~2M
# 48 batch size * 1024 block size * 5 gradaccum * 8 GPUs = 1,966,080
batch_size = 48
block_size = 1024
gradient_accumulation_steps = 5 * 8

# total tokens: 48 * 1024 * 40 * 5000 = 9,830,400,000 ≈ 10B
max_iters = 5000
lr_decay_iters = 5000

# eval stuff
eval_interval = 1000
eval_iters = 200
log_interval = 10

# weight decay
weight_decay = 1e-1
