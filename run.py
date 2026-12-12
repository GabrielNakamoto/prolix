from model import Transformer
import numpy as np, yaml
from tinygrad import Tensor, dtypes, TinyJit, Variable, Device
from tinygrad.helpers import Timing, GlobalCounters
import tinygrad.nn as nn
import tiktoken, sys

# top-k + temperatiure
def _sample(logits, temp, k):
  probs = (logits.float() / temp).softmax()
  vals, idx = probs.topk(k)
  return idx[vals.multinomial()]

def inference(prompt, config):
  enc, hp = tiktoken.get_encoding('gpt2'), config['hyperparams']
  model = Transformer(hp['n_layers'], enc.n_vocab, hp['d_model'], config['training']['ctx_len'], hp['d_head'], hp['n_heads'], hp['n_heads'])
  nn.state.load_state_dict(model, nn.state.safe_load("model.safetensor"))

  temp, k, start_pos = 1.0, 20, 0

  # pre-fill
  prompt_toks = enc.encode_ordinary(prompt)
  with Timing("prefill in: "):
    last_tok = _sample(model(Tensor(prompt_toks, dtype=dtypes.uint16).unsqueeze(0), start_pos, use_cache=True)[0,-1], temp, k).item()
  start_pos += len(prompt_toks)
  generated = enc.decode([last_tok])

  @TinyJit
  def decode(last_tok, start_pos): return _sample(model(last_tok, start_pos, use_cache=True)[0,-1], temp, k)

  for _ in range(50):
    v = Variable("start_pos", 0, config['training']['ctx_len']).bind(start_pos)
    last_tok = Tensor([last_tok], dtype=dtypes.uint16).unsqueeze(0)
    # gflops, gb/s
    with Timing("decode: ", on_exit=lambda et: f", {GlobalCounters.global_ops/1e9:.2f} gflops, {GlobalCounters.global_mem/1e9:.2f} GB/s"):
      last_tok = decode(last_tok, v).item()
    generated += enc.decode([last_tok])
    print(prompt + generated)
    start_pos += 1

if __name__ == "__main__":
  if len(sys.argv) < 3:
    print(f"usage: {sys.argv[0]} <config> <prompt>")
    exit(0)
  inference(sys.argv[2], yaml.safe_load(open(sys.argv[1], "r")))
