"""
GPT语言模型的完整定义，所有代码都在这个单一文件中。
Full definition of a GPT Language Model, all of it in this single file.

参考资料 References:
1) OpenAI官方发布的GPT-2 TensorFlow实现:
   https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers的PyTorch实现:
   https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

# ============================== 导入依赖 ==============================
import math  # 导入数学库，用于计算平方根等数学运算
import inspect  # 导入inspect模块，用于检查函数签名（检测AdamW是否支持fused参数）
from dataclasses import dataclass  # 导入dataclass装饰器，用于创建配置类

import torch  # 导入PyTorch深度学习框架
import torch.nn as nn  # 导入神经网络模块
from torch.nn import functional as F  # 导入函数式API，提供激活函数、损失函数等

# ============================== LayerNorm层 ==============================
class LayerNorm(nn.Module):
    """
    带可选偏置的层归一化。
    LayerNorm but with an optional bias. 
    PyTorch原生不支持简单地设置bias=False，所以我们自定义实现。
    
    层归一化用于稳定深度网络的训练，对每个样本的特征维度进行归一化。
    """

    def __init__(self, ndim, bias):
        """
        初始化LayerNorm层。
        
        Args:
            ndim: 归一化的维度大小（通常是嵌入维度n_embd）
            bias: 是否使用偏置参数
        """
        super().__init__()  # 调用父类nn.Module的初始化方法
        self.weight = nn.Parameter(torch.ones(ndim))  # 创建可学习的缩放参数gamma，初始化为全1
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None  # 如果bias=True，创建偏置参数beta，初始化为全0；否则为None

    def forward(self, input):
        """
        前向传播：对输入进行层归一化。
        
        Args:
            input: 输入张量，形状为 (..., ndim)
            
        Returns:
            归一化后的张量，形状不变
        """
        # 调用PyTorch的layer_norm函数进行归一化
        # 参数: 输入、归一化形状、缩放参数、偏置参数、epsilon（防止除零）
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

# ============================== 因果自注意力层 ==============================
class CausalSelfAttention(nn.Module):
    """
    因果自注意力机制（Causal Self-Attention）。
    
    "因果"意味着每个位置只能关注它之前的位置（包括自己），
    不能看到未来的信息。这是自回归语言模型的核心特性。
    
    实现了多头注意力（Multi-Head Attention），将注意力分成多个"头"，
    每个头可以学习关注不同类型的信息。
    """

    def __init__(self, config):
        """
        初始化因果自注意力层。
        
        Args:
            config: GPTConfig配置对象，包含模型超参数
        """
        super().__init__()  # 调用父类初始化
        # 断言：嵌入维度必须能被头数整除（每个头的维度 = n_embd / n_head）
        assert config.n_embd % config.n_head == 0
        
        # ===== 线性投影层 =====
        # Query、Key、Value的投影合并在一个线性层中，输出维度是3倍的嵌入维度
        # 这样做是为了计算效率，后续会split成三部分
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # 输出投影层：将多头注意力的输出投影回原始维度
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        
        # ===== 正则化层（Dropout） =====
        self.attn_dropout = nn.Dropout(config.dropout)  # 注意力权重的dropout
        self.resid_dropout = nn.Dropout(config.dropout)  # 残差连接的dropout
        
        # ===== 保存配置参数 =====
        self.n_head = config.n_head  # 注意力头数
        self.n_embd = config.n_embd  # 嵌入维度
        self.dropout = config.dropout  # dropout概率
        
        # ===== Flash Attention检测 =====
        # Flash Attention是一种高效的注意力计算方法，需要PyTorch >= 2.0
        # 检查是否支持scaled_dot_product_attention函数
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            # 如果不支持Flash Attention，打印警告
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # 创建因果掩码（下三角矩阵）
            # 注意力只能关注当前位置及之前的位置
            # 形状: (1, 1, block_size, block_size)，用于广播
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        """
        前向传播：计算因果自注意力。
        
        Args:
            x: 输入张量，形状为 (B, T, C)
               B = batch size（批量大小）
               T = sequence length（序列长度）
               C = embedding dimensionality（嵌入维度，即n_embd）
               
        Returns:
            输出张量，形状为 (B, T, C)
        """
        B, T, C = x.size()  # 解包输入维度：批量大小、序列长度、嵌入维度

        # ===== 计算Q、K、V =====
        # 通过c_attn线性层计算，然后按最后一个维度split成三部分
        # 每部分形状: (B, T, n_embd)
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        
        # ===== 重塑为多头格式 =====
        # 将嵌入维度拆分成 n_head 个头，每个头的维度是 C // n_head
        # 然后转置，使head维度在sequence维度之前，便于并行计算
        # 最终形状: (B, n_head, T, head_size)，其中 head_size = C // n_head
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # ===== 计算注意力 =====
        # 因果自注意力: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # 使用Flash Attention（高效CUDA内核实现）
            # is_causal=True 自动应用因果掩码
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, 
                attn_mask=None,  # 不需要显式掩码，因为is_causal=True
                dropout_p=self.dropout if self.training else 0,  # 训练时使用dropout
                is_causal=True  # 启用因果注意力
            )
        else:
            # 手动实现注意力机制
            # 1. 计算注意力分数: Q @ K^T / sqrt(d_k)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            # 2. 应用因果掩码：将未来位置的注意力设为负无穷，T：当前序列长度
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            # 3. Softmax归一化，得到注意力权重
            att = F.softmax(att, dim=-1)
            # 4. 对注意力权重应用dropout
            att = self.attn_dropout(att)
            # 5. 加权求和: attention_weights @ V
            # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
            y = att @ v
        
        # ===== 重组多头输出 =====
        # 转置并合并所有头的输出
        # (B, nh, T, hs) -> (B, T, nh, hs) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # ===== 输出投影 =====
        # 通过输出投影层，并应用残差dropout
        y = self.resid_dropout(self.c_proj(y))
        return y

# ============================== MLP前馈网络 ==============================
class MLP(nn.Module):
    """
    多层感知机（MLP）/ 前馈神经网络（Feed-Forward Network）。
    
    Transformer中的MLP用于对每个位置的表示进行非线性变换。
    结构: Linear -> GELU -> Linear -> Dropout
    中间层维度是输入维度的4倍（这是GPT-2的设计）。
    """

    def __init__(self, config):
        """
        初始化MLP层。
        
        Args:
            config: GPTConfig配置对象
        """
        super().__init__()  # 调用父类初始化
        # 第一个线性层：升维，从n_embd到4*n_embd
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        # GELU激活函数（Gaussian Error Linear Unit）
        # GPT-2使用GELU而不是ReLU，因为GELU更平滑
        self.gelu    = nn.GELU()
        # 第二个线性层：降维，从4*n_embd回到n_embd
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        # Dropout正则化
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """
        前向传播：对输入进行非线性变换。
        
        Args:
            x: 输入张量，形状为 (B, T, n_embd)
            
        Returns:
            输出张量，形状为 (B, T, n_embd)
        """
        x = self.c_fc(x)    # 线性变换：升维 (B, T, n_embd) -> (B, T, 4*n_embd)
        x = self.gelu(x)    # 激活函数
        x = self.c_proj(x)  # 线性变换：降维 (B, T, 4*n_embd) -> (B, T, n_embd)
        x = self.dropout(x) # Dropout正则化
        return x

# ============================== Transformer Block ==============================
class Block(nn.Module):
    """
    Transformer块（Block）。
    
    这是Transformer的基本构建单元，包含：
    1. 自注意力子层（带残差连接和层归一化）
    2. MLP子层（带残差连接和层归一化）
    
    GPT使用"Pre-LN"结构，即在子层之前应用层归一化，
    而不是原始Transformer的"Post-LN"结构。
    """

    def __init__(self, config):
        """
        初始化Transformer块。
        
        Args:
            config: GPTConfig配置对象
        """
        super().__init__()  # 调用父类初始化
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)  # 第一个层归一化（用于注意力之前）
        self.attn = CausalSelfAttention(config)  # 因果自注意力层
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)  # 第二个层归一化（用于MLP之前）
        self.mlp = MLP(config)  # MLP前馈网络

    def forward(self, x):
        """
        前向传播：依次通过注意力和MLP，使用残差连接。
        
        Args:
            x: 输入张量，形状为 (B, T, n_embd)
            
        Returns:
            输出张量，形状为 (B, T, n_embd)
        """
        # 自注意力子层 + 残差连接
        # Pre-LN: 先归一化，再注意力，然后加上残差
        x = x + self.attn(self.ln_1(x))
        # MLP子层 + 残差连接
        # Pre-LN: 先归一化，再MLP，然后加上残差
        x = x + self.mlp(self.ln_2(x))
        return x

# ============================== GPT配置类 ==============================
@dataclass
class GPTConfig:
    """
    GPT模型的配置类。
    
    使用@dataclass装饰器自动生成__init__等方法。
    所有参数都有默认值，可以在实例化时覆盖。
    """
    block_size: int = 1024  # 最大序列长度（上下文窗口大小）
    vocab_size: int = 50304  # 词表大小，GPT-2原始是50257，这里填充到64的倍数以提高计算效率
    n_layer: int = 12  # Transformer块的数量（深度）
    n_head: int = 12  # 注意力头数
    n_embd: int = 768  # 嵌入维度（隐藏层大小）
    dropout: float = 0.0  # Dropout概率，预训练时通常为0，微调时可以设置为0.1+
    bias: bool = True  # 是否在Linear和LayerNorm中使用偏置，False稍微好一点且更快

# ============================== GPT主模型 ==============================
class GPT(nn.Module):
    """
    GPT（Generative Pre-trained Transformer）语言模型。
    
    这是一个自回归语言模型，用于预测序列中的下一个token。
    模型架构：
    1. Token嵌入 + 位置嵌入
    2. N个Transformer块
    3. 最终层归一化
    4. 语言模型头（输出词表大小的logits）
    """

    def __init__(self, config):
        """
        初始化GPT模型。
        
        Args:
            config: GPTConfig配置对象
        """
        super().__init__()  # 调用父类初始化
        # 断言必要参数不为空
        assert config.vocab_size is not None  # 词表大小必须指定
        assert config.block_size is not None  # 上下文大小必须指定
        self.config = config  # 保存配置

        # ===== 构建Transformer模块 =====
        # 使用ModuleDict来组织子模块，便于管理和访问
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),  # token嵌入表（Word Token Embedding）
            wpe = nn.Embedding(config.block_size, config.n_embd),  # 位置嵌入表（Word Position Embedding）
            drop = nn.Dropout(config.dropout),  # 嵌入后的dropout
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),  # n_layer个Transformer块
            ln_f = LayerNorm(config.n_embd, bias=config.bias),  # 最终层归一化（Final LayerNorm）
    
        # 语言模型头：将隐藏状态映射到词表大小的logits
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # ===== 权重绑定（Weight Tying）=====
        # 将token嵌入权重与输出层权重绑定
        # 这是一种正则化技术，减少参数量并提高性能
        # 注意：使用torch.compile()时可能会产生警告，目前看似无害
        self.transformer.wte.weight = self.lm_head.weight  # https://paperswithcode.com/method/weight-tying

        # ===== 初始化权重 =====
        # 对所有模块应用自定义权重初始化
        self.apply(self._init_weights)
        # 对残差投影层应用特殊的缩放初始化（根据GPT-2论文）
        # 缩放因子: 1/sqrt(2*n_layer)，用于稳定深层网络的训练
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):  # 只对投影层权重应用
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # 打印模型参数量（以百万为单位）
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        计算模型的参数数量。
        
        Args:
            non_embedding: 如果为True，排除位置嵌入的参数
                          （因为位置嵌入不是真正的"模型参数"）
                          token嵌入不排除，因为与lm_head共享权重
                          
        Returns:
            参数总数
        """
        n_params = sum(p.numel() for p in self.parameters())  # 计算所有参数的元素总数
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()  # 减去位置嵌入的参数量
        return n_params

    def _init_weights(self, module):
        """
        初始化模块权重。
        
        根据模块类型应用不同的初始化策略：
        - Linear层：权重使用正态分布N(0, 0.02)，偏置初始化为0
        - Embedding层：权重使用正态分布N(0, 0.02)
        
        Args:
            module: 要初始化的PyTorch模块
        """
        if isinstance(module, nn.Linear):
            # 线性层：权重使用标准差0.02的正态分布
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                # 如果有偏置，初始化为0
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            # 嵌入层：权重使用标准差0.02的正态分布
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        模型前向传播。
        
        Args:
            idx: 输入token索引，形状为 (B, T)，值域为 [0, vocab_size)
            targets: 目标token索引（用于计算损失），形状为 (B, T)
                    如果为None，则不计算损失（推理模式）
                    
        Returns:
            logits: 预测的logits，形状为 (B, T, vocab_size) 或 (B, 1, vocab_size)
            loss: 交叉熵损失，如果targets为None则返回None
        """
        device = idx.device  # 获取输入所在的设备
        b, t = idx.size()  # 获取批量大小和序列长度
        # 断言序列长度不超过最大上下文长度
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        # 创建位置索引: [0, 1, 2, ..., t-1]
        pos = torch.arange(0, t, dtype=torch.long, device=device)  # 形状: (t,)

        # ===== 前向传播主体 =====
        # 1. 获取token嵌入和位置嵌入
        tok_emb = self.transformer.wte(idx)  # token嵌入，形状: (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)  # 位置嵌入，形状: (t, n_embd)，会自动广播
        # 2. 相加并应用dropout
        x = self.transformer.drop(tok_emb + pos_emb)
        # 3. 依次通过所有Transformer块
        for block in self.transformer.h:
            x = block(x)
        # 4. 最终层归一化
        x = self.transformer.ln_f(x)

        # ===== 计算logits和损失 =====
        if targets is not None:
            # 训练模式：计算所有位置的logits和损失
            logits = self.lm_head(x)  # (b, t, vocab_size)
            # 计算交叉熵损失
            # view(-1, ...)将batch和sequence维度展平
            # ignore_index=-1表示忽略填充的target
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # 推理模式优化：只计算最后一个位置的logits
            # 使用[-1]而不是-1来保持时间维度，形状: (b, 1, n_embd)
            logits = self.lm_head(x[:, [-1], :])  # (b, 1, vocab_size)
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        """
        裁剪模型的上下文长度（block_size）。
        
        这是一种"模型手术"技术，用于将预训练模型适配到更短的上下文长度。
        例如，GPT-2预训练模型使用block_size=1024，但我们可能只需要256。
        
        Args:
            block_size: 新的上下文长度，必须小于等于当前的block_size
        """
        # 断言新的block_size不超过当前值
        assert block_size <= self.config.block_size
        self.config.block_size = block_size  # 更新配置
        # 裁剪位置嵌入，只保留前block_size个
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        # 裁剪每个注意力层的因果掩码
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):  # 只有非Flash Attention才有bias缓冲区
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        """
        从Hugging Face加载预训练的GPT-2权重。
        
        Args:
            model_type: 模型类型，可选 'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'
            override_args: 要覆盖的参数字典（目前只支持覆盖dropout）
            
        Returns:
            加载了预训练权重的GPT模型
        """
        # 检查模型类型是否有效
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {}  # 如果为None，设为空字典
        # 目前只允许覆盖dropout参数
        assert all(k == 'dropout' for k in override_args)
        
        # 延迟导入transformers库，避免不必要的依赖
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # ===== 根据模型类型设置配置 =====
        # 不同GPT-2变体的架构参数
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),   # 124M参数
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024),  # 350M参数
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280),  # 774M参数
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M参数
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        # GPT-2检查点的固定参数
        config_args['vocab_size'] = 50257  # GPT-2的词表大小
        config_args['block_size'] = 1024   # GPT-2的上下文长度
        config_args['bias'] = True         # GPT-2使用偏置
        # 如果指定了dropout覆盖，应用它
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
            
        # ===== 创建本地模型 =====
        config = GPTConfig(**config_args)  # 创建配置
        model = GPT(config)  # 初始化模型
        sd = model.state_dict()  # 获取模型状态字典
        sd_keys = sd.keys()
        # 过滤掉注意力掩码（是buffer不是参数）
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')]

        # ===== 加载HuggingFace模型 =====
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # ===== 复制权重 =====
        # 确保参数名和形状匹配
        sd_keys_hf = sd_hf.keys()
        # 过滤掉HuggingFace模型中的buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')]
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')]
        # 需要转置的权重（OpenAI使用Conv1D，我们使用Linear）
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # 验证键数量匹配
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        
        # 逐个复制参数
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # 需要转置的Conv1D权重
                assert sd_hf[k].shape[::-1] == sd[k].shape  # 验证转置后形状匹配
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())  # 转置并复制
            else:
                # 普通权重直接复制
                assert sd_hf[k].shape == sd[k].shape  # 验证形状匹配
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """
        配置优化器，实现权重衰减的正确应用。
        
        权重衰减（L2正则化）只应用于2D以上的参数（矩阵权重和嵌入），
        不应用于1D参数（偏置和LayerNorm参数）。
        
        Args:
            weight_decay: 权重衰减系数
            learning_rate: 学习率
            betas: AdamW的beta参数元组 (beta1, beta2)
            device_type: 设备类型（'cuda'或'cpu'），用于决定是否使用fused优化
            
        Returns:
            配置好的AdamW优化器
        """
        # 获取所有参数
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # 过滤掉不需要梯度的参数
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        
        # ===== 创建优化器参数组 =====
        # 2D以上的参数（权重矩阵、嵌入）应用权重衰减
        # 1D参数（偏置、LayerNorm参数）不应用权重衰减
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]  # 需要衰减的参数
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]  # 不需要衰减的参数
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        # 打印参数统计信息
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        
        # ===== 创建AdamW优化器 =====
        # 检查是否支持fused（融合）实现，这在CUDA上更快
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """
        估计模型浮点运算利用率（Model FLOPs Utilization, MFU）。
        
        MFU衡量GPU计算能力的利用效率，以A100的bfloat16峰值性能为基准。
        
        参考: PaLM论文附录B https://arxiv.org/abs/2204.02311
        
        Args:
            fwdbwd_per_iter: 每次迭代的前向+后向传播次数（考虑梯度累积）
            dt: 每次迭代的时间（秒）
            
        Returns:
            MFU比率（0到1之间）
        """
        # 首先估计每次迭代的FLOPS
        N = self.get_num_params()  # 模型参数量
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        # 每个token的FLOPS：6N（前向）+ 6N（后向）= 6N，加上注意力计算
        flops_per_token = 6*N + 12*L*H*Q*T
        # 每次前向+后向的FLOPS
        flops_per_fwdbwd = flops_per_token * T
        # 每次迭代的总FLOPS
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # 计算实际达到的FLOPS（每秒）
        flops_achieved = flops_per_iter * (1.0/dt)
        # A100 GPU的bfloat16峰值性能: 312 TFLOPS
        flops_promised = 312e12
        # MFU = 实际FLOPS / 峰值FLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        自回归生成文本。
        
        给定一个条件序列（prompt），生成后续的token。
        使用temperature和top_k采样来控制生成的多样性。
        
        Args:
            idx: 条件token序列，形状为 (B, T)，LongTensor
            max_new_tokens: 要生成的新token数量
            temperature: 采样温度
                        1.0 = 不变
                        < 1.0 = 更确定性（偏向高概率token）
                        > 1.0 = 更随机（更平均的分布）
            top_k: 只保留概率最高的k个token，其他设为0
            
        Returns:
            生成的完整序列，形状为 (B, T + max_new_tokens)
        """
        for _ in range(max_new_tokens):  # 逐个生成token
            # ===== 处理过长的序列 =====
            # 如果序列超过上下文长度，只使用最后block_size个token
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            
            # ===== 前向传播获取logits =====
            logits, _ = self(idx_cond)  # (B, 1, vocab_size) 因为推理模式
            
            # ===== 采样过程 =====
            # 1. 获取最后一个位置的logits并应用temperature
            logits = logits[:, -1, :] / temperature  # (B, vocab_size)
            
            # 2. 可选：top-k采样
            if top_k is not None:
                # 找到第k大的值，将小于它的logits设为负无穷
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # 3. softmax得到概率分布
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size)
            
            # 4. 从分布中采样一个token
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            
            # ===== 添加到序列 =====
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

        return idx