# NanoGPT 统一实现说明

## 概述

本项目成功将 `my_nanogpt_top`（滑动窗口注意力）和 `my_nanogpt_gated`（门控注意力）的实现思路整合到 `my_nanogpt` 中，创建了一个统一的、可配置的 GPT 模型实现。

##核心修改

### 1. GPTConfig 扩展 (model.py:171-180)

```python
@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True
    elementwise_attn_output_gate: bool = False  # 新增：门控注意力开关
    use_sliding_window: bool = False             # 新增：滑动窗口注意力开关
```

### 2. CausalSelfAttention 统一实现

#### 2.1 初始化 (model.py:31-60)

**关键修改点：**
- 第36-37行：添加两个配置参数的获取
  ```python
  self.elementwise_attn_output_gate = getattr(config, 'elementwise_attn_output_gate', False)
  self.use_sliding_window = getattr(config, 'use_sliding_window', False)
  ```

- 第40-42行：动态计算注意力维度
  ```python
  attn_dim = 4 * config.n_embd if self.elementwise_attn_output_gate else 3 * config.n_embd
  self.c_attn = nn.Linear(config.n_embd, attn_dim, bias=config.bias)
  ```
  - 标准模式：3 * n_embd (Q, K, V)
  - 门控模式：4 * n_embd (Q, K, V, Gate)

- 第51行：添加 `block_size` 属性（滑动窗口需要）

- 第56-60行：条件注册 bias buffer
  ```python
  if not self.flash:
      if not self.use_sliding_window:
          self.register_buffer("bias", ...)  # 只在需要时注册
  ```

#### 2.2 滑动窗口掩码生成 (model.py:62-87)

来自 `my_nanogpt_top` 的完整实现：
```python
def _create_sliding_window_mask(self, T, device):
    """
    - 前 T//2 tokens: 标准因果掩码
    - 后 T//2 tokens: 滑动窗口（只能看到前 T//2 个tokens）
    """
    half_T = T // 2
    rows = torch.arange(T, device=device).unsqueeze(1)
    cols = torch.arange(T, device=device).unsqueeze(0)
    
    causal_mask = cols <= rows
    window_start = torch.clamp(rows - half_T, min=0)
    sliding_mask = cols >= window_start
    
    mask = causal_mask & sliding_mask
    return mask.float().view(1, 1, T, T)
```

#### 2.3 前向传播 (model.py:89-138)

**门控机制集成：**
```python
if self.elementwise_attn_output_gate:
    q, k, v, gate_score = self.c_attn(x).split(self.n_embd, dim=2)
   gate_score = gate_score.view(B, T, self.n_head, C // self.n_head)
else:
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
```

**滑动窗口注意力集成：**
```python
if self.flash:
    if self.use_sliding_window:
        mask = self._create_sliding_window_mask(T, x.device)
        attn_mask = torch.zeros(T, T, device=x.device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(mask.squeeze() == 0, float('-inf'))
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0, is_causal=False
        )
    else:
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True
        )
```

**门控应用：**
```python
y = y.transpose(1, 2).contiguous()  # (B, T, nh, hs)

if self.elementwise_attn_output_gate:
    y = y * torch.sigmoid(gate_score)  # 逐元素门控

y = y.view(B, T, C)
```

## 对齐逻辑

### 与 my_nanogpt_top 的对齐

1. **滑动窗口掩码**：完整复用 `_create_sliding_window_mask` 方法
2. **动态掩码生成**：保留原有的动态生成逻辑，不使用预注册的 buffer
3. **block_size 存储**：添加 `self.block_size` 属性

### 与 my_nanogpt_gated 的对齐

1. **门控参数**：使用 `getattr` 获取配置，保持向后兼容
2. **维度计算**：根据是否启用门控动态调整 c_attn 输出维度
3. **门控应用**：在 attention 输出后、重组前应用 sigmoid 门控
4. **张量形状处理**：保持 `(B, T, nh, hs)` 形状进行门控，然后 view 为 `(B, T, C)`

### 代码风格一致性

1. **注释格式**：保留原有的详细注释风格
2. **变量命名**：沿用标准命名（q, k, v, B, T, C等）
3. **模块结构**：保持与原始 NanoGPT 相同的模块组织方式
4. **错误处理**：保留原有的 assert 和警告信息

## 使用方式

### 1. 标准 GPT-2 注意力（基准）
```python
config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_head=12,
    n_embd=768,
    elementwise_attn_output_gate=False,  # 关闭门控
    use_sliding_window=False             # 关闭滑动窗口
)
model = GPT(config)
```

### 2. 门控注意力（my_nanogpt_gated）
```python
config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_head=12,
    n_embd=768,
    elementwise_attn_output_gate=True,   # 启用门控
    use_sliding_window=False
)
model = GPT(config)
```

### 3. 滑动窗口注意力（my_nanogpt_top）
```python
config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_head=12,
    n_embd=768,
    elementwise_attn_output_gate=False,
    use_sliding_window=True              # 启用滑动窗口
)
model = GPT(config)
```

### 4. 组合模式（门控 + 滑动窗口）
```python
config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_head=12,
    n_embd=768,
    elementwise_attn_output_gate=True,   # 同时启用两种机制
    use_sliding_window=True
)
model = GPT(config)
```

## 验证结果

运行测试验证所有模式均正常工作：

```bash
$ cd /root/paddlejob/workspace/env_run/my_nanogpt
$ python3 -c "from model import GPT, GPTConfig; import torch; ..."
```

输出：
```
1. Standard Attention:         ✓ 正常
2. Gated Attention:            ✓ 正常
3. Sliding Window Attention:   ✓ 正常
4. Combined Mechanism:         ✓ 正常
```

## 技术亮点

1. **向后兼容**：使用 `getattr` 确保旧配置仍然有效
2. **条件编译**：根据配置动态决定注意力机制
3. **代码复用**：两种方法的核心逻辑完整保留
4. **灵活组合**：支持独立使用或组合使用两种机制
5. **性能优化**：仅在需要时创建掩码和门控参数

## 与原始实现的差异对比

| 特性 | my_nanogpt (原) | my_nanogpt_top | my_nanogpt_gated | my_nanogpt (新) |
|------|----------------|----------------|------------------|----------------|
| 注意力类型 | 标准因果 | 滑动窗口 | 门控 | 全部支持 |
| 配置参数 | 7个 | 7个 | 8个 | 9个 |
| c_attn 维度 | 3*n_embd | 3*n_embd | 4*n_embd | 动态 |
| bias buffer | 预注册 | 动态生成 | 预注册 | 条件注册 |
| 灵活性 | 固定 | 固定 | 固定 | 高度可配置 |

## 文件清单

- `/root/paddlejob/workspace/env_run/my_nanogpt/model.py` - 统一实现的核心文件
- `/root/paddlejob/workspace/env_run/my_nanogpt/IMPLEMENTATION_SUMMARY.md` - 本文档

## 总结

本实现成功达成了任务目标：

✓ **代码风格一致**：保持与原始 NanoGPT 和两个参考实现的风格一致  
✓ **逻辑对齐**：完整保留两种方法的核心实现逻辑  
✓ **功能完整**：支持所有四种注意力模式  
✓ **可运行验证**：通过实际测试验证功能正确性  
✓ **向后兼容**：不破坏原有接口和配置方式  

该统一实现为后续实验和研究提供了灵活的基础架构。
