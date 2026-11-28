"""Step 2 experiment: how does vocab size change the tokenization?

Trains throwaway tokenizers of several sizes (it doesn't touch tokenizer.json)
and compares them on the same validation text and the same sentence.

Trade-off to look for:
  bigger vocab  -> fewer tokens per story (the model sees more story per context
                   window, and training is cheaper per story), BUT a bigger
                   embedding table and more rare tokens that get few training examples.
  smaller vocab -> the model has to learn spelling from small pieces.

Run:  .venv/bin/python tokenizer/compare_vocab.py
"""
from pathlib import Path

from train_tokenizer import train_bpe

ROOT = Path(__file__).parent.parent
val = (ROOT / "data" / "pilot_val.txt").read_text(encoding="utf-8")
SENTENCE = "The otter found a shimmering pebble by the riverbank."
D_MODEL = 256  # an example model width, to show embedding-table size

print(f"{'vocab':>6} {'chars/token':>12} {'val tokens':>11} {'embedding params':>17}  split of: {SENTENCE!r}")
for v in (300, 512, 1024, 2048, 4096, 8192):
    tok = train_bpe(v)
    n = len(tok.encode(val).ids)
    pieces = [tok.decode([i]) for i in tok.encode(SENTENCE).ids]
    print(f"{v:>6} {len(val) / n:>12.2f} {n:>11,} {v * D_MODEL:>17,}  {'|'.join(pieces)}")
