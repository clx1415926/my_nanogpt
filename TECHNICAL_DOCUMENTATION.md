# NanoGPT 技术文档

## 目录

1. [项目概述](#1-项目概述)
2. [代码架构](#2-代码架构)
3. [核心模块详解](#3-核心模块详解)
4. [训练流程](#4-训练流程)
5. [推理流程](#5-推理流程)
6. [数据准备流程](#6-数据准备流程)
7. [配置系统](#7-配置系统)
8. [文件清单](#8-文件清单)

---

## 1. 项目概述

NanoGPT 是一个简洁的 GPT（Generative Pre-trained Transformer）语言模型实现，由 Andrej Karpathy 开发。项目特点：

- **简洁性**：完整的 GPT 模型定义在单个文件 `model.py` 中（约330行）
- **高效性**：支持 Flash Attention、混合精度训练、torch.compile 等优化
- **灵活性**：支持从头训练、恢复训练、加载预训练权重
- **可扩展性**：支持单 GPU 和多 GPU 分布式训练（DDP）

### 1.1 支持的模型规模

| 模型名称　　 | 层数 | 注意力头数 | 嵌入维度 | 参数量 |
| --------------| ------| ------------| ----------| --------|
| GPT-2　　　　| 12　 | 12　　　　 | 768　　　| 124M　 |
| GPT-2 Medium | 24　 | 16　　　　 | 1024　　 | 350M　 |
| GPT-2 Large　| 36　 | 20　　　　 | 1280　　 | 774M　 |
| GPT-2 XL　　 | 48　 | 25　　　　 | 1600　　 | 1558M　|

---

## 2. 代码架构

```
my_nanogpt/
├── model.py              # 核心：GPT模型定义
├── train.py              # 核心：训练脚本
├── sample.py             # 核心：文本生成脚本
├── bench.py              # 辅助：性能基准测试
├── configurator.py       # 辅助：配置管理系统
├── config/               # 配置文件目录
│   ├── eval_gpt2*.py     # 各规模GPT-2评估配置
│   ├── train_gpt2.py     # GPT-2训练配置
│   ├── train_shakespeare_char.py  # 字符级训练配置
│   └── finetune_shakespeare.py    # 微调配置
└── data/                 # 数据目录
    ├── openwebtext/      # OpenWebText数据集
    ├── shakespeare/      # Shakespeare（BPE编码）
    └── shakespeare_char/ # Shakespeare（字符级）
```

### 2.1 模块依赖关系

```
┌─────────────────┐
│  configurator   │ ←─ 被所有脚本exec()执行
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌─────────────────┐
│    train.py     │────▶│    model.py     │
└─────────────────┘     └─────────────────┘
                               ▲
┌─────────────────┐            │
│   sample.py     │────────────┤
└─────────────────┘            │
                               │
┌─────────────────┐            │
│    bench.py     │────────────┘
└─────────────────┘
```

---

## 3. 核心模块详解

### 3.1 model.py - GPT模型定义

**文件路径**: `my_nanogpt/model.py`  
**总行数**: 331行

#### 3.1.1 类结构概览

| 类名　　　　　　　　　| 行号范围 | 功能描述　　　　　　 |
| -----------------------| ----------| ----------------------|
| `LayerNorm`　　　　　 | 18-27　　| 带可选偏置的层归一化 |
| `CausalSelfAttention` | 29-76　　| 因果自注意力机制　　 |
| `MLP`　　　　　　　　 | 78-92　　| 前馈神经网络　　　　 |
| `Block`　　　　　　　 | 94-106　 | Transformer块　　　　|
| `GPTConfig`　　　　　 | 108-116　| 模型配置数据类　　　 |
| `GPT`　　　　　　　　 | 118-330　| GPT主模型　　　　　　|

#### 3.1.2 LayerNorm 层归一化

**位置**: `model.py` 第18-27行

```
功能: 实现带可选偏置的层归一化
原因: PyTorch原生LayerNorm不支持简单地设置bias=False
```

**核心方法**:
- `__init__(self, ndim, bias)`: 初始化缩放参数和偏置参数
- `forward(self, input)`: 调用F.layer_norm进行归一化

#### 3.1.3 CausalSelfAttention 因果自注意力

**位置**: `model.py` 第29-76行

```
功能: 实现多头因果自注意力机制
特点: 
  - 支持Flash Attention (PyTorch >= 2.0)
  - 因果掩码确保只关注历史位置
```

**初始化** (`__init__`, 第31-50行):
1. 创建Q/K/V合并投影层 `c_attn` (第35行)
2. 创建输出投影层 `c_proj` (第37行)
3. 初始化dropout层 (第39-40行)
4. 检测Flash Attention支持 (第45行)
5. 若不支持Flash，创建因果掩码 (第49-50行)

**前向传播** (`forward`, 第52-76行):
1. 计算Q、K、V (第56行)
2. 重塑为多头格式 (第57-59行)
3. 计算注意力 (第62-71行):
   - Flash Attention路径 (第64行)
   - 手动注意力路径 (第67-71行)
4. 重组多头输出 (第72行)
5. 输出投影和dropout (第75行)

#### 3.1.4 MLP 前馈网络

**位置**: `model.py` 第78-92行

```
结构: Linear(n_embd → 4*n_embd) → GELU → Linear(4*n_embd → n_embd) → Dropout
```

#### 3.1.5 Block Transformer块

**位置**: `model.py` 第94-106行

```
结构 (Pre-LN):
  x = x + Attention(LayerNorm(x))
  x = x + MLP(LayerNorm(x))
```

#### 3.1.6 GPTConfig 配置类

**位置**: `model.py` 第108-116行

| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `block_size` | 1024 | 最大序列长度 |
| `vocab_size` | 50304 | 词表大小(填充到64的倍数) |
| `n_layer` | 12 | Transformer层数 |
| `n_head` | 12 | 注意力头数 |
| `n_embd` | 768 | 嵌入维度 |
| `dropout` | 0.0 | Dropout概率 |
| `bias` | True | 是否使用偏置 |

#### 3.1.7 GPT 主模型

**位置**: `model.py` 第118-330行

**主要方法**:

| 方法 | 行号 | 功能 |
|-----|------|------|
| `__init__` | 120-148 | 初始化模型结构和权重 |
| `get_num_params` | 150-160 | 计算参数数量 |
| `_init_weights` | 162-168 | 权重初始化 |
| `forward` | 170-193 | 前向传播 |
| `crop_block_size` | 195-204 | 裁剪上下文长度 |
| `from_pretrained` | 206-261 | 加载预训练权重 |
| `configure_optimizers` | 263-287 | 配置优化器 |
| `estimate_mfu` | 289-303 | 估计GPU利用率 |
| `generate` | 305-330 | 自回归文本生成 |

**forward流程** (第170-193行):
```
输入idx (B, T) 
    ↓
tok_emb = wte(idx)          # token嵌入
pos_emb = wpe(pos)          # 位置嵌入
    ↓
x = dropout(tok_emb + pos_emb)
    ↓
for block in h:             # N个Transformer块
    x = block(x)
    ↓
x = ln_f(x)                 # 最终层归一化
    ↓
logits = lm_head(x)         # 输出logits
    ↓
loss = cross_entropy(...)   # 计算损失（如果有targets）
```

---

### 3.2 train.py - 训练脚本

**文件路径**: `my_nanogpt/train.py`  
**总行数**: 337行

#### 3.2.1 配置参数

**位置**: 第32-78行

| 类别 | 参数 | 行号 | 说明 |
|-----|------|------|------|
| I/O | `out_dir` | 35 | 输出目录 |
| I/O | `eval_interval` | 36 | 评估间隔 |
| I/O | `init_from` | 41 | 初始化方式 |
| 数据 | `dataset` | 47 | 数据集名称 |
| 数据 | `batch_size` | 49 | 批量大小 |
| 数据 | `block_size` | 50 | 序列长度 |
| 模型 | `n_layer/n_head/n_embd` | 52-54 | 架构参数 |
| 优化器 | `learning_rate` | 58 | 学习率 |
| 优化器 | `weight_decay` | 60 | 权重衰减 |
| 调度 | `warmup_iters` | 66 | 预热步数 |
| 调度 | `lr_decay_iters` | 67 | 衰减步数 |

#### 3.2.2 核心函数

| 函数 | 行号 | 功能 |
|-----|------|------|
| `get_batch(split)` | 116-131 | 获取一个训练/验证批次 |
| `estimate_loss()` | 215-228 | 评估训练集和验证集损失 |
| `get_lr(it)` | 231-242 | 计算学习率（余弦调度+预热） |

#### 3.2.3 训练主循环

**位置**: 第249-336行

```
while True:
    ├── 更新学习率 (258-260行)
    ├── 定期评估和保存检查点 (263-288行)
    ├── 梯度累积循环 (292-305行)
    │   ├── 前向传播
    │   ├── 损失缩放
    │   ├── 预取下一批次
    │   └── 反向传播
    ├── 梯度裁剪 (307-309行)
    ├── 优化器步进 (311-314行)
    ├── 日志记录 (317-327行)
    └── 检查终止条件 (332-333行)
```

---

### 3.3 sample.py - 文本生成脚本

**文件路径**: `my_nanogpt/sample.py`  
**总行数**: 90行

#### 3.3.1 主要流程

| 步骤 | 行号 | 描述 |
|-----|------|------|
| 配置初始化 | 11-23 | 设置默认参数 |
| 随机种子设置 | 26-32 | 确保可复现性 |
| 模型加载 | 35-54 | 从检查点或预训练模型加载 |
| 编码器设置 | 57-74 | 设置tokenizer |
| 文本生成 | 84-89 | 调用model.generate() |

---

### 3.4 bench.py - 性能基准测试

**文件路径**: `my_nanogpt/bench.py`  
**总行数**: 118行

#### 3.4.1 两种测试模式

1. **PyTorch Profiler模式** (第66-94行)
   - 详细分析CPU/CUDA活动
   - 输出TensorBoard日志
   - 记录FLOPS

2. **简单时间基准测试** (第96-117行)
   - 两阶段：预热(10步) + 正式测量(20步)
   - 计算每迭代时间和MFU

---

### 3.5 configurator.py - 配置系统

**文件路径**: `my_nanogpt/configurator.py`  
**总行数**: 48行

#### 3.5.1 工作原理

```python
# 在train.py等脚本中:
exec(open('configurator.py').read())
```

#### 3.5.2 参数解析逻辑

**位置**: 第20-47行

```
for arg in sys.argv[1:]:
    ├── 不含'=' → 配置文件 → exec(open(arg).read())
    └── 含'=' → 命令行参数 → 解析 --key=value
        ├── 尝试 literal_eval(value) 转换类型
        ├── 类型检查（必须与默认值类型一致）
        └── 覆盖 globals()[key]
```

---

## 4. 训练流程

### 4.1 完整训练流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                        训练启动                                  │
│  python train.py [config_file] [--param=value ...]             │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  1. 配置加载 (train.py: 76-78行)                                │
│     exec(open('configurator.py').read())                        │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  2. 分布式初始化 (train.py: 82-100行)                           │
│     ├─ DDP模式: init_process_group()                           │
│     └─ 单GPU模式: master_process = True                        │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  3. 数据加载器初始化 (train.py: 114-131行)                      │
│     get_batch(split) → 使用np.memmap读取bin文件                 │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  4. 模型初始化 (train.py: 146-193行)                            │
│     ├─ 'scratch': GPT(GPTConfig(**model_args))                 │
│     ├─ 'resume': torch.load() + model.load_state_dict()        │
│     └─ 'gpt2*': GPT.from_pretrained()                          │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  5. 优化器配置 (train.py: 196-202行)                            │
│     model.configure_optimizers() → AdamW                        │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  6. 可选编译 (train.py: 205-208行)                              │
│     torch.compile(model)                                        │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  7. DDP包装 (train.py: 211-212行)                               │
│     model = DDP(model, device_ids=[ddp_local_rank])            │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  8. 主训练循环 (train.py: 249-333行)                            │
│                                                                  │
│     while iter_num <= max_iters:                                │
│       ├─ 8.1 更新学习率 get_lr(iter_num)                        │
│       ├─ 8.2 定期评估 estimate_loss()                           │
│       ├─ 8.3 保存检查点 torch.save()                            │
│       ├─ 8.4 梯度累积循环                                        │
│       │     for micro_step in gradient_accumulation_steps:      │
│       │       ├─ forward: logits, loss = model(X, Y)           │
│       │       ├─ scale: loss /= gradient_accumulation_steps     │
│       │       ├─ prefetch: X, Y = get_batch('train')            │
│       │       └─ backward: scaler.scale(loss).backward()        │
│       ├─ 8.5 梯度裁剪 clip_grad_norm_()                         │
│       ├─ 8.6 优化器步进 scaler.step(optimizer)                  │
│       └─ 8.7 日志记录                                            │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 学习率调度

**函数**: `get_lr(it)` (train.py: 231-242行)

```
学习率
   ↑
   │    ╭────────────────────────────────────────────╮
lr │   ╱                                              ╲
   │  ╱    余弦衰减                                    ╲
   │ ╱                                                  ╲___________
min│╱                                                              
   └──────────────────────────────────────────────────────────────→ 迭代
   0    warmup_iters                    lr_decay_iters        max_iters
        (预热阶段)        (余弦衰减阶段)           (最小学习率阶段)
```

---

## 5. 推理流程

### 5.1 文本生成流程

**入口**: `sample.py`  
**核心方法**: `GPT.generate()` (model.py: 305-330行)

```
┌─────────────────────────────────────────────────────────────────┐
│  输入: prompt文本                                                │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  1. 编码 (sample.py: 80行)                                      │
│     start_ids = encode(start)                                   │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  2. 自回归生成循环 (model.py: 312-328行)                         │
│     for _ in range(max_new_tokens):                             │
│       ├─ 裁剪序列至block_size (314行)                           │
│       ├─ 前向传播获取logits (316行)                              │
│       ├─ 应用temperature (318行)                                 │
│       ├─ 可选top-k筛选 (320-322行)                               │
│       ├─ softmax得到概率 (324行)                                 │
│       ├─ 采样下一个token (326行)                                 │
│       └─ 拼接到序列 (328行)                                      │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  3. 解码 (sample.py: 88行)                                      │
│     decode(y[0].tolist())                                       │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  输出: 生成的文本                                                │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 采样参数说明

| 参数 | 作用 | 取值范围 |
|-----|------|---------|
| `temperature` | 控制随机性 | `<1.0`: 更确定, `>1.0`: 更随机 |
| `top_k` | 限制候选token数 | 正整数，如200 |

---

## 6. 数据准备流程

### 6.1 OpenWebText数据准备

**脚本**: `data/openwebtext/prepare.py` (82行)

```
┌─────────────────────────────────────────────────────────────────┐
│  1. 加载数据集 (23行)                                            │
│     dataset = load_dataset("openwebtext")                       │
│     约800万文档，54GB                                            │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  2. 创建验证集 (26-27行)                                         │
│     train_test_split(test_size=0.0005)                          │
│     训练集: ~800万, 验证集: ~4000                                │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  3. BPE分词 (43-56行)                                            │
│     tiktoken.get_encoding("gpt2")                               │
│     encode_ordinary() + 添加EOT token                           │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  4. 写入二进制文件 (59-74行)                                     │
│     np.memmap → train.bin (~17GB, ~9B tokens)                   │
│                  val.bin (~8.5MB, ~4M tokens)                    │
└─────────────────────────────────────────────────────────────────┘
```

### 6.2 Shakespeare数据准备（BPE）

**脚本**: `data/shakespeare/prepare.py` (34行)

```
下载input.txt → 90/10分割 → tiktoken BPE编码 → train.bin/val.bin
                                               (301,966 / 36,059 tokens)
```

### 6.3 Shakespeare数据准备（字符级）

**脚本**: `data/shakespeare_char/prepare.py` (69行)

```
下载input.txt → 构建字符词表(65字符) → 90/10分割 → 编码 
    → train.bin/val.bin + meta.pkl
      (1,003,854 / 111,540 tokens)
```

---

## 7. 配置系统

### 7.1 配置覆盖优先级

```
默认值 (train.py) < 配置文件 (config/*.py) < 命令行参数 (--key=value)
```

### 7.2 使用示例

```bash
# 使用配置文件
python train.py config/train_shakespeare_char.py

# 使用配置文件 + 命令行覆盖
python train.py config/train_shakespeare_char.py --batch_size=32 --compile=False

# 仅使用命令行参数
python train.py --batch_size=32 --n_layer=6
```

---

## 8. 文件清单

### 8.1 核心代码文件

| 文件 | 行数 | 主要功能 |
|-----|------|---------|
| `model.py` | 331 | GPT模型定义 |
| `train.py` | 337 | 训练脚本 |
| `sample.py` | 90 | 文本生成 |
| `bench.py` | 118 | 性能基准测试 |
| `configurator.py` | 48 | 配置管理 |

### 8.2 配置文件

| 文件 | 行数 | 用途 |
|-----|------|------|
| `config/eval_gpt2.py` | 9 | GPT-2 Base评估 |
| `config/eval_gpt2_medium.py` | 9 | GPT-2 Medium评估 |
| `config/eval_gpt2_large.py` | 9 | GPT-2 Large评估 |
| `config/eval_gpt2_xl.py` | 9 | GPT-2 XL评估 |
| `config/train_gpt2.py` | 26 | GPT-2训练 |
| `config/train_shakespeare_char.py` | 38 | 字符级训练 |
| `config/finetune_shakespeare.py` | 26 | Shakespeare微调 |

### 8.3 数据准备脚本

| 文件 | 行数 | 输出 |
|-----|------|------|
| `data/openwebtext/prepare.py` | 82 | train.bin, val.bin |
| `data/shakespeare/prepare.py` | 34 | train.bin, val.bin |
| `data/shakespeare_char/prepare.py` | 69 | train.bin, val.bin, meta.pkl |

---

## 附录A: 关键类和函数索引

### model.py

| 名称 | 类型 | 行号 |
|-----|------|------|
| `LayerNorm` | class | 18-27 |
| `LayerNorm.__init__` | method | 21-24 |
| `LayerNorm.forward` | method | 26-27 |
| `CausalSelfAttention` | class | 29-76 |
| `CausalSelfAttention.__init__` | method | 31-50 |
| `CausalSelfAttention.forward` | method | 52-76 |
| `MLP` | class | 78-92 |
| `MLP.__init__` | method | 80-85 |
| `MLP.forward` | method | 87-92 |
| `Block` | class | 94-106 |
| `Block.__init__` | method | 96-101 |
| `Block.forward` | method | 103-106 |
| `GPTConfig` | dataclass | 108-116 |
| `GPT` | class | 118-330 |
| `GPT.__init__` | method | 120-148 |
| `GPT.get_num_params` | method | 150-160 |
| `GPT._init_weights` | method | 162-168 |
| `GPT.forward` | method | 170-193 |
| `GPT.crop_block_size` | method | 195-204 |
| `GPT.from_pretrained` | classmethod | 206-261 |
| `GPT.configure_optimizers` | method | 263-287 |
| `GPT.estimate_mfu` | method | 289-303 |
| `GPT.generate` | method | 305-330 |

### train.py

| 名称 | 类型 | 行号 |
|-----|------|------|
| `get_batch` | function | 116-131 |
| `estimate_loss` | function | 215-228 |
| `get_lr` | function | 231-242 |

---

## 附录B: 常用命令

```bash
# 准备OpenWebText数据
cd data/openwebtext && python prepare.py

# 准备Shakespeare字符级数据
cd data/shakespeare_char && python prepare.py

# 训练字符级Shakespeare模型
python train.py config/train_shakespeare_char.py

# 在MacBook上训练（CPU）
python train.py config/train_shakespeare_char.py --device=cpu --compile=False

# 8 GPU分布式训练GPT-2
torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py

# 评估GPT-2 XL
python train.py config/eval_gpt2_xl.py

# 从检查点生成文本
python sample.py --out_dir=out-shakespeare-char

# 性能基准测试
python bench.py --compile=True --device=cuda

# 使用PyTorch Profiler
python bench.py --profile=True
```

---

*文档版本: 1.0*  
*生成日期: 2025年1月*