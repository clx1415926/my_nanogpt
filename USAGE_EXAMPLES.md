# NanoGPT 统一实现使用示例

## 快速开始

### 1. 标准 GPT-2 模式（原始实现）

```python
from model import GPT, GPTConfig

config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_head=12,
    n_embd=768,
    # 默认即为标准模式
)
model = GPT(config)
```

### 2. 门控注意力模式（my_nanogpt_gated）

```python
from model import GPT, GPTConfig

config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_head=12,
    n_embd=768,
    elementwise_attn_output_gate=True,  # 启用门控机制
)
model = GPT(config)
```

### 3. 滑动窗口模式（my_nanogpt_top）

```python
from model import GPT, GPTConfig

config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_head=12,
    n_embd=768,
    use_sliding_window=True,  # 启用滑动窗口
)
model = GPT(config)
```

### 4. 组合模式（新功能）

```python
from model import GPT, GPTConfig

config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_head=12,
    n_embd=768,
    elementwise_attn_output_gate=True,  # 同时启用
    use_sliding_window=True,            # 两种机制
)
model = GPT(config)
```

## 训练示例

```python
import torch
from model import GPT, GPTConfig

# 创建模型
config = GPTConfig(
    block_size=256,
    vocab_size=50304,
    n_layer=6,
    n_head=6,
    n_embd=384,
    dropout=0.2,
    elementwise_attn_output_gate=True,  # 可选
    use_sliding_window=True,            # 可选
)
model = GPT(config)

# 准备数据
batch_size = 4
seq_len = 256
input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

# 前向传播
logits, loss = model(input_ids, targets)

# 反向传播
loss.backward()
```

## 推理示例

```python
import torch
from model import GPT, GPTConfig

# 加载模型
config = GPTConfig(...)
model = GPT(config)
model.eval()

# 生成文本
start_ids = torch.tensor([[1, 2, 3, 4, 5]])  # 起始token序列
generated = model.generate(
    start_ids,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50
)

print(f"Generated sequence: {generated}")
```

## 配置参数说明

### GPTConfig 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `block_size` | int | 1024 | 最大序列长度 |
| `vocab_size` | int | 50304 | 词表大小 |
| `n_layer` | int | 12 | Transformer 层数 |
| `n_head` | int | 12 | 注意力头数 |
| `n_embd` | int | 768 | 嵌入维度 |
| `dropout` | float | 0.0 | Dropout 比例 |
| `bias` | bool | True | 是否使用 bias |
| `elementwise_attn_output_gate` | bool | False | **门控注意力开关** |
| `use_sliding_window` | bool | False | **滑动窗口注意力开关** |

## 对比三种实现

```python
import torch
from model import GPT, GPTConfig

torch.manual_seed(42)

configs = {
    "标准模式": GPTConfig(
        block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128,
        elementwise_attn_output_gate=False,
        use_sliding_window=False
    ),
    "门控模式": GPTConfig(
        block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128,
        elementwise_attn_output_gate=True,
        use_sliding_window=False
    ),
    "滑动窗口模式": GPTConfig(
        block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128,
        elementwise_attn_output_gate=False,
        use_sliding_window=True
    ),
    "组合模式": GPTConfig(
        block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128,
        elementwise_attn_output_gate=True,
        use_sliding_window=True
    ),
}

for name, config in configs.items():
    model = GPT(config)
    params = model.get_num_params()
    print(f"{name:15s}: {params/1e6:.2f}M 参数")
```

## 注意事项

1. **参数兼容性**: 门控注意力会增加 `c_attn` 层的参数量（从 3*n_embd 到 4*n_embd）
2. **计算效率**: 滑动窗口模式在长序列上可以减少计算复杂度
3. **组合使用**: 两种机制可以同时启用，提供最大的灵活性
4. **向后兼容**: 不设置新参数时，模型行为与原始 NanoGPT 完全一致

## 相关文件

- `model.py` - 核心模型实现
- `IMPLEMENTATION_SUMMARY.md` - 详细技术文档
- `train.py` - 训练脚本（保持与原项目兼容）
