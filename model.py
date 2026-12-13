# take ~4 of a decent Transformer decoder LM pre-trained from first principles
# this is the science of the future...
import numpy as np, sys, wandb, yaml
from typing import Union
from tinygrad import Tensor, dtypes, TinyJit, Context, Variable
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

# TODO: SWA, DSA, MLA
class MultiHeadAttention:
  def __init__(self, d_model, d_head, n_kv_heads, n_q_heads, rope_thetas, max_ctx):
    self.d_head, self.n_kv_heads, self.n_q_heads, self.max_ctx = d_head, n_kv_heads, n_q_heads, max_ctx
    self.proj_k = nn.Linear(d_model, d_head*n_kv_heads, bias=False)
    self.proj_q = nn.Linear(d_model, d_head*n_q_heads, bias=False)
    self.proj_v = nn.Linear(d_model, d_head*n_kv_heads, bias=False)
    self.q_norm, self.k_norm = nn.RMSNorm(d_head), nn.RMSNorm(d_head)
    self.rope_cos, self.rope_sin = rope_thetas
    self.rope_cos.is_param, self.rope_sin.is_param = False, False
    self.proj_o = nn.Linear(d_model, d_model)
  def __call__(self, x:Tensor, start_pos:Union[Variable,int,None], mask, use_cache=False):
    B, S, _ = x.shape
    q = self.proj_q(x).reshape(B, S, self.n_q_heads, self.d_head).transpose(1,2)

    k = self.proj_k(x).reshape(B, S, self.n_kv_heads, self.d_head).transpose(1,2)
    v = self.proj_v(x).reshape(B, S, self.n_kv_heads, self.d_head).transpose(1,2)

    if self.n_kv_heads != self.n_q_heads and self.n_kv_heads > 1: # GQA enable broadcasting
      k = k.repeat_interleave(self.n_q_heads // self.n_kv_heads, dim=1)
      v = v.repeat_interleave(self.n_q_heads // self.n_kv_heads, dim=1)

    if use_cache and not hasattr(self, "kv_cache"):
      self.kv_cache = Tensor.zeros(2, B, self.n_kv_heads, self.max_ctx, self.d_head, dtype=k.dtype).contiguous().realize()

    cos, sin = self.rope_cos[..., start_pos:start_pos+S, :], self.rope_sin[..., start_pos:start_pos+S, :]
    q, k = _apply_rotary_emb(self.q_norm(q), cos, sin), _apply_rotary_emb(self.k_norm(k), cos, sin)

    if use_cache:
      self.kv_cache[:, :, :, start_pos:start_pos+S].assign(Tensor.stack(k, v).realize())
      k, v = self.kv_cache[0, :, :, :start_pos+S], self.kv_cache[1, :, :, :start_pos+S]

    l = (q @ k.transpose(-2,-1)) / np.sqrt(self.d_head)
    if mask is not None: l += mask
    a = l.softmax() @ v
    o = a.transpose(1,2).flatten(2)
    return self.proj_o(o)

# **** FeedForward Blocks ****
class SwiGLU:
  def __init__(self, d_model, d_ff):
    # d_ff = int(2./3 * d_ff) # same # params as vanilla FFN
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
  def __init__(self, d_model, d_head, n_kv_heads, n_q_heads, rope_cos_sin, max_ctx):
    self.attn_norm = nn.RMSNorm(d_model)
    self.ffn = SwiGLU(d_model, d_model*4)
    self.ffn_norm = nn.RMSNorm(d_model)
    self.attn = MultiHeadAttention(d_model, d_head, n_kv_heads, n_q_heads, rope_cos_sin, max_ctx)
  def __call__(self, x:Tensor, start_pos:Union[Variable,int], mask, use_cache=False):
    h = x + self.attn(self.attn_norm(x), start_pos, mask, use_cache)
    return h + self.ffn(self.ffn_norm(x))

class Transformer:
  def __init__(self, n_layers, vocab_size, d_model, ctx_len, d_head, n_kv_heads, n_q_heads):
    self.embedding = Tensor.normal(vocab_size, d_model, std=2e-2)
    cos_sin = _precompute_rope_thetas(ctx_len, d_head)
    self.layers = [TransformerBlock(d_model, d_head, n_kv_heads, n_q_heads, cos_sin, ctx_len) for _ in range(n_layers)]
    self.out_proj = nn.Linear(d_model, vocab_size)
    self.out_norm = nn.RMSNorm(d_model)
    # tie equivalent shape embedding matrics, drops ~25.7m params
    self.out_proj.weight = self.embedding
  def __call__(self, x:Tensor, start_pos:Union[Variable, int], use_cache=False):
    x, S = self.embedding[x], x.shape[1]

    # causal mask for prefill, cached
    if not use_cache or x.shape[1] > 1:
      mask = Tensor.full((1, 1, S, start_pos+S), -float('inf'), dtype=x.dtype).triu(start_pos+1)
    else: mask = None

    for b in self.layers: x = b(x, start_pos, mask, use_cache)
    return self.out_proj(self.out_norm(x)) # un-embed from residual stream (B, S, vocab)
