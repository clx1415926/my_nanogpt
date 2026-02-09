"""
Test script to verify the combined implementation supports all attention mechanisms
"""

import torch
from model import GPT, GPTConfig

def test_standard_attention():
    """Test baseline GPT-2 attention"""
    print("\n" + "="*60)
    print("Testing Standard Attention (Baseline)")
    print("="*60)
    
    config = GPTConfig(
        block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128,
        dropout=0.0, bias=True,
        elementwise_attn_output_gate=False, use_sliding_window=False
    )
    model = GPT(config)
    
    batch_size, seq_len = 2, 64
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    logits, loss = model(idx, targets)
    
    print(f"✓ Input shape: {idx.shape}")
    print(f"✓ Output logits shape: {logits.shape}")
    print(f"✓ Loss: {loss.item():.4f}")
    print(f"✓ Model parameters: {model.get_num_params()/1e6:.2f}M")
    return model

def test_gated_attention():
    """Test gated attention mechanism"""
    print("\n" + "="*60)
    print("Testing Gated Attention")
    print("="*60)
    
    config = GPTConfig(
        block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128,
        dropout=0.0, bias=True,
        elementwise_attn_output_gate=True, use_sliding_window=False
    )
    model = GPT(config)
    
    batch_size, seq_len = 2, 64
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
   logits, loss = model(idx, targets)
    
    print(f"✓ Input shape: {idx.shape}")
    print(f"✓ Output logits shape: {logits.shape}")
    print(f"✓ Loss: {loss.item():.4f}")
    print(f"✓ Model parameters: {model.get_num_params()/1e6:.2f}M")
    print(f"✓ Gate mechanism enabled")
    return model

def test_sliding_window_attention():
    """Test sliding window attention mechanism"""
    print("\n" + "="*60)
    print("Testing Sliding Window Attention")
    print("="*60)
    
    config = GPTConfig(
        block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128,
        dropout=0.0, bias=True,
        elementwise_attn_output_gate=False, use_sliding_window=True
    )
    model = GPT(config)
    
    batch_size, seq_len = 2, 64
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    logits, loss = model(idx, targets)
    
    print(f"✓ Input shape: {idx.shape}")
    print(f"✓ Output logits shape: {logits.shape}")
    print(f"✓ Loss: {loss.item():.4f}")
    print(f"✓ Model parameters: {model.get_num_params()/1e6:.2f}M")
    print(f"✓ Sliding window mechanism enabled")
    return model

def test_combined_attention():
    """Test combined gated + sliding window attention"""
    print("\n" + "="*60)
    print("Testing Combined Gated + Sliding Window Attention")
    print("="*60)
    
    config = GPTConfig(
        block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128,
        dropout=0.0, bias=True,
        elementwise_attn_output_gate=True, use_sliding_window=True
    )
    model = GPT(config)
    
    batch_size, seq_len = 2, 64
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    logits, loss = model(idx, targets)
    
    print(f"✓ Input shape: {idx.shape}")
    print(f"✓ Output logits shape: {logits.shape}")
    print(f"✓ Loss: {loss.item():.4f}")
    print(f"✓ Model parameters: {model.get_num_params()/1e6:.2f}M")
    print(f"✓ Both mechanisms enabled")
    return model

if __name__ == "__main__":
    print("\n" + "="*60)
    print("NanoGPT Combined Implementation Test Suite")
    print("="*60)
    torch.manual_seed(42)
    
    try:
        test_standard_attention()
        test_gated_attention()
        test_sliding_window_attention()
        test_combined_attention()
        
       print("\n" + "="*60)
        print("✓ All tests passed successfully!")
        print("="*60)
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
