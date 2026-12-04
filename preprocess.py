import os, re, hashlib, shutil, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, tiktoken

# Tokenize the local prose/ corpus into two uint16 memmaps: train.bin + valid.bin
# Layout matches the old TinyStories pipeline: GPT-2 BPE ids, EOS between documents.
#
# The final artifacts are single files.  To stay parallel *and* memory-bounded we
# tokenize each book on a worker thread into a temp shard, then concatenate shards
# in file order into one memmap and delete the temp dir.

CORPUS = "prose"
TRAIN_BIN = "train.bin"
VALID_BIN = "valid.bin"
VALID_EVERY = 50        # ~2% of books held out, whole books so no token leakage
WORKERS = min(8, os.cpu_count() or 4)
STRIP_GUTENBERG = False # flip on to drop PG license headers/footers before tokenizing
COPY_CHUNK = 1 << 23    # 8M tokens (~16MB) copied at a time

enc = tiktoken.get_encoding("gpt2")
EOS = enc.eot_token

START_RE = re.compile(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END_RE = re.compile(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)


def read_text(path):
  with open(path, encoding="utf-8", errors="replace") as f:
    txt = f.read()
  if STRIP_GUTENBERG:
    s, e = START_RE.search(txt), END_RE.search(txt)
    if s and e and e.start() > s.end():
      txt = txt[s.end():e.start()]
  return txt


def tokenize(args):
  path, shard = args
  ids = enc.encode_ordinary(read_text(path))
  ids.append(EOS)
  arr = np.asarray(ids, dtype=np.uint16)
  arr.tofile(shard)
  return path, len(arr)


def is_valid(fn):
  h = int.from_bytes(hashlib.blake2b(fn.encode(), digest_size=4).digest(), "big")
  return h % VALID_EVERY == 0


def build(paths, out_path):
  shards = [os.path.join(tmp, f"{i:05d}.u16") for i in range(len(paths))]
  total = 0
  with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futs = [ex.submit(tokenize, (p, s)) for p, s in zip(paths, shards)]
    for i, f in enumerate(as_completed(futs), 1):
      _, n = f.result()
      total += n
      if i % 100 == 0 or i == len(paths):
        print(f"  {i}/{len(paths)} books, {total/1e6:.1f}M tokens", flush=True)

  mm = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(total,))
  off = 0
  for s in shards:
    sm = np.memmap(s, dtype=np.uint16, mode="r")
    for i in range(0, len(sm), COPY_CHUNK):
      chunk = sm[i:i+COPY_CHUNK]
      mm[off:off+len(chunk)] = chunk
      off += len(chunk)
    del sm
    os.remove(s)
  mm.flush()
  del mm
  assert off == total
  return total


if __name__ == "__main__":
  files = sorted(f for f in os.listdir(CORPUS) if f.endswith(".txt"))
  assert files, f"no .txt files in {CORPUS}/"

  # big books first keeps the thread pool from ending on one straggler
  files.sort(key=lambda f: -os.path.getsize(os.path.join(CORPUS, f)))

  valid = [f for f in files if is_valid(f)]
  train = [f for f in files if not is_valid(f)]
  assert valid and train, "split produced an empty side; adjust VALID_EVERY"
  print(f"{len(files)} books -> {len(train)} train / {len(valid)} valid "
        f"({WORKERS} workers)", flush=True)

  tmp = tempfile.mkdtemp(prefix="pg-tokens-")
  try:
    print("train:", flush=True)
    n_train = build([os.path.join(CORPUS, f) for f in train], TRAIN_BIN)
    print("valid:", flush=True)
    n_valid = build([os.path.join(CORPUS, f) for f in valid], VALID_BIN)
  finally:
    shutil.rmtree(tmp, ignore_errors=True)

  print(f"train.bin: {n_train/1e6:.1f}M tokens ({n_train*2/1e6:.0f} MB)")
  print(f"valid.bin: {n_valid/1e6:.1f}M tokens ({n_valid*2/1e6:.0f} MB)")
  print(f"total:     {(n_train+n_valid)/1e6:.1f}M tokens, "
        f"valid share {n_valid/(n_train+n_valid)*100:.1f}%")
