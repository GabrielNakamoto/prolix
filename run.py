from model import Transformer
import numpy as np, yaml
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Timing
import tinygrad.nn as nn
import tiktoken, sys

def sample(prompt, config):
  enc, hp = tiktoken.get_encoding('gpt2'), config['hyperparams']
  model = Transformer(hp['n_layers'], enc.n_vocab, hp['d_model'], config['training']['ctx_len'], hp['d_head'], hp['n_heads'], hp['n_heads'])
  nn.state.load_state_dict(model, nn.state.safe_load("model.safetensor"))

  temp, k = 0.85, 20

  # pre-fill
  last_tok = model(Tensor(enc.encode_ordinary(prompt), dtype=dtypes.uint16).unsqueeze(0), temp, k).item()
  generated = enc.decode([last_tok])

  # decode
  for _ in range(250):
    last_tok = model(Tensor([last_tok], dtype=dtypes.uint16).unsqueeze(0), temp, k).item()
    generated += enc.decode([last_tok])
    print(prompt + generated)

if __name__ == "__main__":
  if len(sys.argv) < 3:
    print(f"usage: {sys.argv[0]} <config> <prompt>")
    exit(0)
  sample(sys.argv[2], yaml.safe_load(open(sys.argv[1], "r")))
