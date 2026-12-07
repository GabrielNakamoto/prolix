# take ~4 of a decent Transformer decoder LM pre-trained from first principles
# this is the science of the future...
import numpy as np, sys, wandb, yaml
from tinygrad import Tensor, dtypes, TinyJit, Context
import tinygrad.nn as nn
from functools import partial

# RoPE sin/cos positional embedding
def _precompute_rope_thetas(seq_len, d_head, base=10000):
  channel_range = Tensor.arange(0, d_head, 2)
  inv_freq = 1.0 / (base ** (channel_range / d_head))
  t = Tensor.arange(seq_len)
  freqs = Tensor.einsum('i,j->ij', t, inv_freq)
  cos, sin = freqs.cos(), freqs.sin()
  # has to broadcast across transposed q/k
  return cos[None, None, :, :], sin[None, None, :, :]

def _apply_rotary_emb(x, cos, sin):
  d = x.shape[3] // 2
  # split into 2d then apply rotation matrix
  x1, x2 = x[..., :d], x[..., d:]
  y1 = x1 * cos     + x2 * sin
  y2 = x1 * (-sin)  + x2 * cos
  return y1.cat(y2, dim=3)

# **** Attention Mechanisms ****
class MultiHeadAttention:
  def __init__(self, d_model, d_head, n_kv_heads, n_q_heads, rope_thetas):
    self.d_head, self.n_kv_heads, self.n_q_heads = d_head, n_kv_heads, n_q_heads
    self.proj_k = nn.Linear(d_model, d_head*n_kv_heads, bias=False)
    self.proj_q = nn.Linear(d_model, d_head*n_q_heads, bias=False)
    self.proj_v = nn.Linear(d_model, d_head*n_kv_heads, bias=False)
    self.q_norm, self.k_norm = nn.RMSNorm(d_head), nn.RMSNorm(d_head)
    self.rope_cos, self.rope_sin = rope_thetas
    self.rope_cos.is_param = False
    self.rope_sin.is_param = False
    self.proj_o = nn.Linear(d_model, d_model)

  def __call__(self, x:Tensor):
    B, S, _ = x.shape
    q = self.proj_q(x).reshape(B, S, self.n_q_heads, self.d_head).transpose(1,2)
    k = self.proj_k(x).reshape(B, S, self.n_kv_heads, self.d_head).transpose(1,2)
    v = self.proj_v(x).reshape(B, S, self.n_kv_heads, self.d_head).transpose(1,2)

    q, k = self.q_norm(q), self.k_norm(k)
    cos, sin = self.rope_cos[..., :S, :], self.rope_sin[..., :S, :]
    q, k = _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)

    mask = Tensor.full((S, S), True).tril()

    l = (q @ k.transpose(-2,-1)) / np.sqrt(self.d_head)
    a = (l + mask.where(0.0, -np.inf)).softmax() @ v
    o = a.transpose(1,2).flatten(2)
    return self.proj_o(o)

# **** FeedForward Blocks ****
class SwiGLU:
  def __init__(self, d_model, d_ff):
    self.proj_in = nn.Linear(d_model, d_ff)
    self.proj_gate = nn.Linear(d_model, d_ff)
    self.proj_out = nn.Linear(d_ff, d_model)

  def __call__(self, x: Tensor):
    h = self.proj_gate(x) * self.proj_in(x).silu()
    return self.proj_out(h)

class FFN:
  def __init__(self, d_model, d_ff):
    self.proj_in = nn.Linear(d_model, d_ff)
    self.proj_out = nn.Linear(d_ff, d_model)
  def __call__(self, x:Tensor): return self.proj_out(self.proj_in(x).relu())

class TransformerBlock:
  def __init__(self, d_model, d_head, n_kv_heads, n_q_heads, rope_cos_sin):
    self.attn_norm = nn.RMSNorm(d_model)
    self.ffn_in = nn.Linear(d_model, d_model*4, bias=False)
    self.ffn_out = nn.Linear(d_model*4, d_model, bias=False)
    self.ffn_norm = nn.RMSNorm(d_model)
    self.attn = MultiHeadAttention(d_model, d_head, n_kv_heads, n_q_heads, rope_cos_sin)

  def __call__(self, x:Tensor):
    h = x + self.attn(self.attn_norm(x))
    return h + self.ffn_out(self.ffn_in(self.ffn_norm(x)).relu())

class Transformer:
  def __init__(self, n_layers, vocab_size, d_model, ctx_len, d_head, n_kv_heads, n_q_heads):
    self.embedding = Tensor.normal(vocab_size, d_model, std=2e-2)
    cos_sin = _precompute_rope_thetas(ctx_len, d_head)
    self.layers = [TransformerBlock(d_model, d_head, n_kv_heads, n_q_heads, cos_sin) for _ in range(n_layers)]
    self.out_proj = nn.Linear(d_model, vocab_size)
    # tie equivalent shape embedding matrics, drops ~25.7m params
    self.out_proj.weight = self.embedding

  def __call__(self, x:Tensor):
    x = self.embedding[x]
    out = x.sequential(self.layers)
    return self.out_proj(out)
