from model import Transformer
import numpy as np
from tinygrad import Tensor, dtypes
import tinygrad.nn as nn
import tiktoken, sys

def sample(prompt):
  enc = tiktoken.get_encoding('gpt2')
  d_model, d_head, n_heads, n_layers = 512, 128, 4, 6
  vocab_size, ctx_len = enc.n_vocab, 512
  model = Transformer(n_layers, vocab_size, d_model, ctx_len, d_head, n_heads, n_heads)
  nn.state.load_state_dict(model, nn.state.safe_load("model.safetensor"))

  # overparamaterization to dataset?
  total_params = sum(p.numel() for p in nn.state.get_parameters(model))
  print(f"# params: {total_params/1e6:.1f}M, bytes @ bf16: {2*total_params/1e6:.1f}mb")

  temperature, k = 1.0, 40

  ids = enc.encode_ordinary(prompt)
  # TODO: learn/play with different sampling techniques
  # greedy, temperature, top-k, more etc... run ablations
  for _ in range(50):
    x = Tensor(ids, dtype=dtypes.uint16).unsqueeze(0)
    logits = model(x)[0, -1] / temperature
    p = logits.float().softmax().topk(k).numpy()
    ids.append(int(np.random.choice(range(p.shape[0]), p=p)))

    print(enc.decode(ids))

if __name__ == "__main__":
  if len(sys.argv) < 2:
    print(f"usage: {sys.argv[0]} <prompt>")
    exit(0)
  sample(sys.argv[1])
