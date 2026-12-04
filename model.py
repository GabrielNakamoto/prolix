# take ~4 of a decent Transformer decoder LM pre-trained from first principles
# this is the science of the future...
import numpy as np, tiktoken, sys, wandb, yaml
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

  def __call__(self, x:Tensor):
    B, S, _ = x.shape
    q = self.proj_q(x).reshape(B, S, self.n_q_heads, self.d_head).transpose(1,2)
    k = self.proj_k(x).reshape(B, S, self.n_kv_heads, self.d_head).transpose(1,2)
    v = self.proj_v(x).reshape(B, S, self.n_kv_heads, self.d_head).transpose(1,2)

    # truncate rope matrix to current seq len
    cos, sin = self.rope_cos[..., :S, :], self.rope_sin[..., :S, :]
    q, k = _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)
    q, k = self.q_norm(q), self.k_norm(k)

    mask = Tensor.full((S, S), True).tril()

    l = (q @ k.transpose(-2,-1)) / np.sqrt(self.d_head)
    a = (l + mask.where(0.0, -np.inf)).softmax() @ v
    return a.transpose(1,2).flatten(2)

class TransformerBlock:
  def __init__(self, d_model, d_head, n_kv_heads, n_q_heads, rope_cos_sin):
    self.attn_norm = nn.RMSNorm(d_model)
    # d_ff = 4*d_model ~optimal
    self.ffn_in = nn.Linear(d_model, d_model*4, bias=False)
    self.ffn_out = nn.Linear(d_model*4, d_model, bias=False)
    self.ffn_norm = nn.RMSNorm(d_model)
    self.attn = MultiHeadAttention(d_model, d_head, n_kv_heads, n_q_heads, rope_cos_sin)

  # TODO: SwiGLU/ReGLU, maybe ablate
  def __call__(self, x:Tensor):
    h = x + self.attn(self.attn_norm(x))
    return h + self.ffn_out(self.ffn_in(self.ffn_norm(x)).relu())

class Transformer:
  def __init__(self, n_layers, vocab_size, d_model, ctx_len, d_head, n_kv_heads, n_q_heads):
    self.embedding = Tensor.normal(vocab_size, d_model)
    cos_sin = _precompute_rope_thetas(ctx_len, d_head)
    self.layers = [TransformerBlock(d_model, d_head, n_kv_heads, n_q_heads, cos_sin) for _ in range(n_layers)]
    self.out_proj = nn.Linear(d_model, vocab_size)

  def __call__(self, x:Tensor):
    x = self.embedding[x]
    out = x.sequential(self.layers)
    return self.out_proj(out)

enc = tiktoken.get_encoding('gpt2')

# TODO: automate a huge script of automatic ablations that runs on server, sweep across
# permutations of hyperparameters with wandb runs/serialize loss, lr, etc.. over time
def train(config):
  vocab_size = enc.n_vocab
  hp, tp = config['hyperparams'], config['training']
  model = Transformer(
    hp['n_layers'], vocab_size, hp['d_model'], tp['ctx_len'],
    hp['d_head'], hp['n_heads'], hp['n_heads']
  )
  optim = nn.optim.AdamW(nn.state.get_parameters(model))

  # heuristics:
  # * d_model/d_head = n_heads (1:1)
  # * d_model / n_layers ~ 100 (width/depth), may not be as applicable for a tiny model
  print(f"d_model/d_head={hp['d_model']/hp['d_head']:.2f}, n_heads={hp['n_heads']}")
  print(f"d_model/n_layers={hp['d_model']/hp['n_layers']:.2f}")

  # whats the size of the dataset? ~450million tokens at u16
  # coverage = 100*16*512 = 819,200
  # nowhere near overfitting yet, can reasonably do 10x more
  flat = np.memmap("train.bin", dtype=np.uint16, mode='r')
  T = tp['ctx_len']
  train_data = np.lib.stride_tricks.as_strided(
    flat, shape=((flat.shape[0]//T), T + 1), strides=(T * flat.itemsize, flat.itemsize)
  )

  flat = np.memmap("valid.bin", dtype=np.uint16, mode='r')
  valid_data = np.lib.stride_tricks.as_strided(
    flat, shape=((flat.shape[0]//T), T + 1), strides=(T * flat.itemsize, flat.itemsize)
  )
  vx, vy = Tensor(valid_data[:750, :-1], dtype=dtypes.uint16), Tensor(valid_data[:750, 1:], dtype=dtypes.uint16)

  # TODO: figure out heuristics/standard relaitonships between batch size and loss behaviour/quality
  def get_batch():
    idx = np.random.randint(0, train_data.shape[0], tp['batch_size'])
    return Tensor(train_data[idx, :-1]), Tensor(train_data[idx, 1:])

  @TinyJit
  @Context(TRAINING=1)
  def step(bx:Tensor, by:Tensor):
    optim.zero_grad()
    # whats the difference between normal and sparse again?, sparse doesnt need one hot encoded I think
    loss = model(bx).sparse_categorical_crossentropy(by).backward()
    optim.step()
    return loss

  def cosine_decay(t, lr_min, lr_max, t_warmup, t_max): # https://arxiv.org/abs/1608.03983
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos((t*np.pi) / t_max))

  get_lr = partial(cosine_decay,
    lr_min=tp['lr_min'], lr_max=tp['lr_max'], t_warmup=tp['t_warmup'], t_max=tp['n_epochs']
  )

  # run = wandb.init(project="", config=config)

  # Evaluate in batches: running the whole valid set at once materializes (n_seq * ctx_len * vocab) logits, i.e. hundreds of GB.
  def evaluate():
    batch_size = 4
    total_loss, total_tokens = 0.0, 0
    for i in range(0, vx.shape[0], batch_size):
      bx, by = vx[i:i+batch_size], vy[i:i+batch_size]
      logits = model(bx)
      loss = logits.reshape(-1, logits.shape[-1]).sparse_categorical_crossentropy(by.flatten(), reduction='sum')
      total_loss += loss.item()
      total_tokens += by.shape[0] * by.shape[1]
    return np.exp(total_loss / total_tokens)

  for t in range(tp['n_epochs']):
    lr_t = get_lr(t)
    optim.lr.assign(lr_t)
    bx, by = get_batch()
    loss = step(bx, by)

    perp = evaluate()
    print(f"epoch={t}, train loss: {loss.float().item():.4f}, lr={lr_t:.4f}, valid_perplexity={perp:.3f}")

    if t % tp['ckpt_steps'] == 0: nn.state.safe_save(nn.state.get_state_dict(model), "model.safetensor")
    # run.log({"loss":loss.float().item(), "lr_t":lr_t})

def sample(prompt):
  d_model, d_head, n_heads, n_layers = 512, 128, 4, 6
  vocab_size, ctx_len = enc.n_vocab, 512
  model = Transformer(n_layers, vocab_size, d_model, ctx_len, d_head, n_heads, n_heads)
  nn.state.load_state_dict(model, nn.state.safe_load("model.safetensor"))

  # overparamaterization to dataset:
  # # parameters =
  # dataset ~450m * 2 bytes = 500m bytes
  total_params = sum(p.numel() for p in nn.state.get_parameters(model))
  print(f"# params: {total_params/1e6:.1f}M, bytes @ bf16: {2*total_params/1e6:.1f}mb")

  # learn more about this, seems interesting
  # different ranges for different tasks
  # adjusts how unlikely/flat the distribution becomes by dividing logits
  # ex. can encourage creative writing by giving unlikely choices more weight
  temperature = 0.6

  ids = enc.encode_ordinary(prompt)
  # TODO: learn/play with different sampling techniques
  # greedy, temperature, top-k, more etc... run ablations
  for _ in range(50):
    x = Tensor(ids, dtype=dtypes.uint16).unsqueeze(0)
    logits = model(x)[0, -1] / temperature
    p = logits.float().softmax().numpy()
    ids.append(int(np.random.choice(range(p.shape[0]), p=p)))

    print(enc.decode(ids))

if __name__ == "__main__":
  if len(sys.argv) < 2:
    print(f"usage: {sys.argv[0]} train|<prompt>")
    exit(0)
  config = yaml.safe_load(open('config.yaml', 'r'))
  if sys.argv[1] == 'train':
    train(config)
  else:
    sample(sys.argv[1])
