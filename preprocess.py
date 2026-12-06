#!/usr/bin/env python3
"""Rebuild pretraining .bin files for prolix from public corpora.

Outputs (GPT-2 BPE ids, uint16, one EOS appended per document):
  canary   : train_canary.bin (~100M) + valid_canary.bin (~5M)   [TinyStories]
  climbmix : train_abl.bin    (~240M) + valid_abl.bin    (~5M)   [4 shuffle shards]

train.py / run.py hardcode tiktoken 'gpt2' and the filenames train.bin/valid.bin,
so use `./use_data.sh canary|abl` to point train.bin/valid.bin at the chosen pair.
Nothing here touches model.py / train.py / run.py / config.yaml.

Usage:
  python preprocess.py canary
  python preprocess.py climbmix
  python preprocess.py all

Env overrides:
  THREADS=48
  CANARY_TRAIN_TOKENS=100000000  CANARY_VALID_TOKENS=5000000
  CLIMB_TRAIN_SHARDS=0,1,2,3     CLIMB_VALID_SHARD=4  CLIMB_VALID_TOKENS=5000000
"""
import os, json, time, argparse
import numpy as np
import tiktoken
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

enc = tiktoken.get_encoding("gpt2")
EOS = enc.eot_token
THREADS = int(os.environ.get("THREADS", "48"))
STATUS = "preprocess_status.json"

CANARY_REPO = "roneneldan/TinyStories"
CLIMB_REPO = "karpathy/climbmix-400b-shuffle"

CANARY_TRAIN_TOKENS = int(os.environ.get("CANARY_TRAIN_TOKENS", "100000000"))
CANARY_VALID_TOKENS = int(os.environ.get("CANARY_VALID_TOKENS", "5000000"))
CLIMB_TRAIN_SHARDS = [int(x) for x in os.environ.get("CLIMB_TRAIN_SHARDS", "0,1,2,3").split(",") if x != ""]
CLIMB_VALID_SHARD = int(os.environ.get("CLIMB_VALID_SHARD", "4"))
CLIMB_VALID_TOKENS = int(os.environ.get("CLIMB_VALID_TOKENS", "5000000"))


def log(**kw):
  kw["t"] = round(time.time(), 1)
  with open(STATUS, "w") as f:
    json.dump(kw, f)
  print(json.dumps(kw), flush=True)


class Writer:
  """Append documents (token id lists) to a uint16 file, EOS-terminated, up to a cap."""

  def __init__(self, path, cap):
    self.final, self.tmp = path, path + ".part"
    self.f = open(self.tmp, "wb")
    self.cap, self.n, self.docs, self.buf = cap, 0, 0, []
    self._last_log = 0

  def add(self, ids):
    if self.n + len(self.buf) + len(ids) + 1 > self.cap:
      room = max(0, self.cap - self.n - len(self.buf) - 1)
      if room > 0:
        self.buf.extend(ids[:room])
        self.buf.append(EOS)
        self.docs += 1
      self._flush()
      return False
    self.buf.extend(ids)
    self.buf.append(EOS)
    self.docs += 1
    if len(self.buf) >= 6_000_000:
      self._flush()
    return True

  def _flush(self):
    if not self.buf:
      return
    arr = np.asarray(self.buf, dtype=np.uint16)
    self.f.write(arr.tobytes())
    self.n += len(arr)
    self.buf = []

  def maybe_log(self, stage):
    if self.n - self._last_log >= 20_000_000:
      self._last_log = self.n
      log(stage=stage, tokens=self.n, docs=self.docs)

  def close(self):
    self._flush()
    self.f.close()
    os.replace(self.tmp, self.final)
    return self.n, self.docs


def iter_tinystories(path):
  """Yield token id lists, one per story, splitting on the literal <|endoftext|>."""
  with open(path, encoding="utf-8", errors="replace") as f:
    carry = ""
    while True:
      chunk = f.read(8_000_000)
      if not chunk:
        break
      carry += chunk
      parts = carry.split("<|endoftext|>")
      carry = parts.pop()
      texts = [p for p in parts if p.strip()]
      if texts:
        for ids in enc.encode_ordinary_batch(texts, num_threads=THREADS):
          yield ids
    if carry.strip():
      yield enc.encode_ordinary(carry)


def iter_climbmix(shards):
  for i in shards:
    fn = f"shard_{i:05d}.parquet"
    log(stage="climbmix_download", shard=i)
    p = hf_hub_download(repo_id=CLIMB_REPO, repo_type="dataset", filename=fn)
    log(stage="climbmix_downloaded", shard=i, mb=round(os.path.getsize(p) / 1e6, 1))
    pf = pq.ParquetFile(p)
    for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
      texts = [t for t in batch.column("text").to_pylist() if t]
      if not texts:
        continue
      for ids in enc.encode_ordinary_batch(texts, num_threads=THREADS):
        yield ids
    log(stage="climbmix_shard_done", shard=i)


def build_canary():
  t0 = time.time()
  log(stage="canary_start")
  p = hf_hub_download(repo_id=CANARY_REPO, repo_type="dataset", filename="TinyStories-train.txt")
  log(stage="canary_train_downloaded", mb=round(os.path.getsize(p) / 1e6, 1))
  w = Writer("train_canary.bin", CANARY_TRAIN_TOKENS)
  for ids in iter_tinystories(p):
    if not w.add(ids):
      break
    w.maybe_log("canary_train")
  n, d = w.close()
  log(stage="canary_train_done", tokens=n, docs=d, s=round(time.time() - t0, 1))

  vp = hf_hub_download(repo_id=CANARY_REPO, repo_type="dataset", filename="TinyStories-valid.txt")
  vw = Writer("valid_canary.bin", CANARY_VALID_TOKENS)
  for ids in iter_tinystories(vp):
    if not vw.add(ids):
      break
  vn, vd = vw.close()
  log(stage="canary_valid_done", tokens=vn, docs=vd)
  return n, vn


def build_climbmix():
  t0 = time.time()
  log(stage="climbmix_start", shards=CLIMB_TRAIN_SHARDS)
  w = Writer("train_abl.bin", 1 << 62)
  for ids in iter_climbmix(CLIMB_TRAIN_SHARDS):
    w.add(ids)
    w.maybe_log("climbmix_train")
  n, d = w.close()
  log(stage="climbmix_train_done", tokens=n, docs=d, s=round(time.time() - t0, 1))

  vw = Writer("valid_abl.bin", CLIMB_VALID_TOKENS)
  for ids in iter_climbmix([CLIMB_VALID_SHARD]):
    if not vw.add(ids):
      break
  vn, vd = vw.close()
  log(stage="climbmix_valid_done", tokens=vn, docs=vd)
  return n, vn


def verify():
  meta = {"tokenizer": "gpt2", "vocab_size": enc.n_vocab, "eos": EOS, "files": {}}
  for fn in ["train_canary.bin", "valid_canary.bin", "train_abl.bin", "valid_abl.bin"]:
    if not os.path.exists(fn):
      continue
    mm = np.memmap(fn, dtype=np.uint16, mode="r")
    meta["files"][fn] = {"tokens": int(mm.shape[0]), "head": enc.decode(mm[:120].tolist())[:200]}
  with open("data_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
  print(json.dumps(meta, indent=2), flush=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("what", choices=["canary", "climbmix", "all"])
  a = ap.parse_args()
  if a.what in ("canary", "all"):
    build_canary()
  if a.what in ("climbmix", "all"):
    build_climbmix()
  verify()
  log(stage="done")


if __name__ == "__main__":
  main()
