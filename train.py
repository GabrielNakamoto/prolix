import numpy as np, tiktoken, sys, wandb, yaml
from tinygrad import Tensor, dtypes, TinyJit, Context
import tinygrad.nn as nn
from model import Transformer

# TODO: automate a huge script of automatic ablations that runs on server, sweep across
# permutations of hyperparameters with wandb runs/serialize loss, lr, etc.. over time
def train():
  enc = tiktoken.get_encoding('gpt2')
  config = yaml.safe_load(open("config.yaml", "r"))
  logging = True
  vocab_size = enc.n_vocab
  hp, tp = config['hyperparams'], config['training']
  model = Transformer(
    hp['n_layers'], vocab_size, hp['d_model'], tp['ctx_len'],
    hp['d_head'], hp['n_heads'], hp['n_heads']
  )
  optim = nn.optim.AdamW(nn.state.get_parameters(model))

  # whats the size of the dataset? ~450million tokens at u16
  # coverage = 100*16*512 = 819,200
  # nowhere near overfitting yet, can reasonably do 10x more
  flat = np.memmap("train.bin", dtype=np.uint16, mode='r')
  T = tp['ctx_len']
  train_data = np.lib.stride_tricks.as_strided(
    flat, shape=((flat.shape[0]//T), T + 1), strides=(T * flat.itemsize, flat.itemsize)
  )

  # start with ~100k tokens every 100 steps
  valid_flat = np.memmap("valid.bin", dtype=np.uint16, mode='r')
  valid_data = np.lib.stride_tricks.as_strided(valid_flat, shape=((valid_flat.shape[0]//T), T + 1), strides=(T * valid_flat.itemsize, valid_flat.itemsize))
  valid_data = valid_data[:int(1e5//T)]
  vx, vy = Tensor(valid_data[:, :-1], dtype=dtypes.uint16), Tensor(valid_data[:, 1:], dtype=dtypes.uint16)

  # TODO: figure out heuristics/standard relaitonships between batch size and loss behaviour/quality
  def get_batch():
    idx = np.random.randint(0, train_data.shape[0], tp['batch_size'])
    return Tensor(train_data[idx, :-1]), Tensor(train_data[idx, 1:])

  @TinyJit
  @Context(TRAINING=1)
  def step(bx:Tensor, by:Tensor):
    optim.zero_grad()
    loss = model(bx).sparse_categorical_crossentropy(by).backward()
    optim.step()
    return loss

  # @TinyJit
  def batch_eval(x,y): return model(x).sparse_categorical_crossentropy(y)
  def evaluate():
    total, B = 0, 16
    for i in range(valid_data.shape[0] // 16):
      x,y = vx[i*16:(i+1)*16], vy[i*16:(i+1)*16]
      total += batch_eval(x,y).item()
    return total / (valid_data.shape[0] // 16)

  n_steps = int((tp['n_epochs'] * flat.size) // (tp['batch_size'] * tp['ctx_len']))

  def cosine_decay(t):
    if t < tp['warmup_steps']: return tp['lr_max'] * (t + 1) / tp['warmup_steps']
    else:
      tau = (t - tp['warmup_steps']) / (n_steps - tp['warmup_steps'])
      return tp['lr_min'] + 0.5 * (tp['lr_max'] - tp['lr_min'])*(1.0 + np.cos(np.pi * tau))

  if logging: run = wandb.init(project="prolix", config=config)
  valid = 0
  for t in range(n_steps):
    lr_t = cosine_decay(t)
    optim.lr.assign(lr_t)
    bx, by = get_batch()
    loss = step(bx, by)

    if t > 0 and t % tp['valid_steps'] == 0: valid = evaluate()

    print(f"step={t}, train loss: {loss.float().item():.4f}, lr={lr_t:.6f}, valid_loss={valid:.4f}")

    if logging: run.log({"loss":loss.float().item(), "lr_t":lr_t, "valid_nll":valid})
    if t > 0 and t % tp['ckpt_steps'] == 0:
      nn.state.safe_save(nn.state.get_state_dict(model), "model.safetensor")

  nn.state.safe_save(nn.state.get_state_dict(model), "model.safetensor")


if __name__ == "__main__":
  train()
