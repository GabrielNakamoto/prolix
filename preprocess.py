import tiktoken, numpy as np
from datasets import load_dataset

enc = tiktoken.get_encoding('gpt2')
EOS = enc.eot_token
CAP = 500_000_000

if __name__ == "__main__":
  ds = load_dataset("roneneldan/TinyStories", split='train', streaming=True)
  mm = np.memmap('train.bin', dtype=np.uint16, mode='w+', shape=(CAP,))
  n = 0
  for batch in ds.iter(batch_size=2000):
    print(n, flush=True, end='\r')
    buf = []
    for ids in enc.encode_ordinary_batch(batch['text'], num_threads=8):
      buf.extend(ids)
      buf.append(EOS)
    mm[n:n+len(buf)] = buf
    n += len(buf)

  mm.flush()
  print(f"wrote {n/1e6:.1f}M tokens")
