import numpy as np, tiktoken, sys, wandb, yaml, argparse
from tinygrad import Tensor, dtypes, TinyJit, Context
import tinygrad.nn as nn
from model import Transformer

def train(args):
  enc = tiktoken.get_encoding('gpt2')
  config = yaml.safe_load(open(args.dataset + "/config.yaml", "r"))
  vocab_size = enc.n_vocab
  hp, tp = config['hyperparams'], config['training']
  model = Transformer(
    hp['n_layers'], vocab_size, hp['d_model'], tp['ctx_len'],
    hp['d_head'], hp['n_heads'], hp['n_heads']
  )
  optim = nn.optim.AdamW(nn.state.get_parameters(model))

  flat = np.memmap(args.dataset + "/train.bin", dtype=np.uint16, mode='r')
  T = tp['ctx_len']
  train_data = np.lib.stride_tricks.as_strided(
    flat, shape=((flat.shape[0]//T), T + 1), strides=(T * flat.itemsize, flat.itemsize)
  )

  valid_flat = np.memmap(args.dataset + "/valid.bin", dtype=np.uint16, mode='r')
  valid_data = np.lib.stride_tricks.as_strided(valid_flat, shape=((valid_flat.shape[0]//T), T + 1), strides=(T * valid_flat.itemsize, valid_flat.itemsize))
  valid_data = valid_data[:int(1e5//T)]
  vx, vy = Tensor(valid_data[:, :-1], dtype=dtypes.uint16), Tensor(valid_data[:, 1:], dtype=dtypes.uint16)

  def get_batch():
    idx = np.random.randint(0, train_data.shape[0], tp['batch_size'])
    return Tensor(train_data[idx, :-1]), Tensor(train_data[idx, 1:])

  @TinyJit
  @Context(TRAINING=1)
  def step(bx:Tensor, by:Tensor, lr:Tensor):
    optim.lr.assign(lr)
    optim.zero_grad()
    loss = model(bx, 0).sparse_categorical_crossentropy(by).backward()
    optim.step()
    return loss

  # @TinyJit
  def batch_eval(x,y): return model(x, 0).sparse_categorical_crossentropy(y, reduction='none').float().mean()
  def evaluate():
    total, B = 0, 16
    for i in range(valid_data.shape[0] // 16):
      x,y = vx[i*16:(i+1)*16], vy[i*16:(i+1)*16]
      total += batch_eval(x,y).float().item()
    return total / (valid_data.shape[0] // 16)

  n_steps = int((tp['n_epochs'] * flat.size) // (tp['batch_size'] * tp['ctx_len']))
  warmup_steps = int(n_steps * tp['warmup_factor'])

  def cosine_decay(t):
    if t < warmup_steps: return tp['lr_max'] * (t + 1) / warmup_steps
    else:
      tau = (t - warmup_steps) / (n_steps - warmup_steps)
      return tp['lr_min'] + 0.5 * (tp['lr_max'] - tp['lr_min'])*(1.0 + np.cos(np.pi * tau))

  if args.log: run = wandb.init(project="prolix", config=config)
  valid = 0
  for t in range(n_steps):
    lr_t = cosine_decay(t)
    bx, by = get_batch()
    loss = step(bx, by, Tensor([lr_t], dtype=dtypes.float32))

    if t > 0 and t % tp['valid_steps'] == 0: valid = evaluate()

    print(f"step={t}, train loss: {loss.float().item():.4f}, lr={lr_t:.6f}, valid_loss={valid:.4f}")

    if args.log: run.log({"loss":loss.float().item(), "lr_t":lr_t, "valid_nll":valid})
    if t > 0 and t % tp['ckpt_steps'] == 0:
      with Context(BEAM=0):
        nn.state.safe_save(nn.state.get_state_dict(model), "model.safetensor")

  with Context(BEAM=0):
    nn.state.safe_save(nn.state.get_state_dict(model), "model.safetensor")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(prog='train')
  parser.add_argument('-d', '--dataset', default='tinystories')
  parser.add_argument('--log', action=argparse.BooleanOptionalAction, default=False)
  args = parser.parse_args()
  train(args)
