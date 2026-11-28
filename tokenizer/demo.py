"""Step 2 demo: see how text gets split into tokens.

Run:  .venv/bin/python tokenizer/demo.py
      .venv/bin/python tokenizer/demo.py "Your own sentence here."
"""
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).parent.parent
tok = Tokenizer.from_file(str(Path(__file__).parent / "tokenizer.json"))


def show(text: str) -> None:
    ids = tok.encode(text).ids
    # Decode each id on its own so we see exactly what text each token stands for.
    # A leading space is shown as "·" so you can see that it belongs to the token.
    pieces = [tok.decode([i], skip_special_tokens=False).replace(" ", "·") for i in ids]
    print(f"\n{text!r}")
    print(f"  {len(text)} chars -> {len(ids)} tokens")
    print("  " + " | ".join(pieces))
    print("  ids:", ids)


examples = sys.argv[1:] or [
    "Once upon a time, there was a little girl named Lily.",        # very common text
    "The otter found a shimmering pebble by the riverbank.",        # rarer words
    "Photosynthesis converts sunlight into chemical energy.",       # real-world words it never saw
    "<|human|>Why is the sky blue?<|end|><|child|>Because the sky is a big blue blanket!<|end|>",
]
for e in examples:
    show(e)

# How compact is the encoding overall? Measured on validation text the tokenizer never saw.
val = (ROOT / "data" / "pilot_val.txt").read_text(encoding="utf-8")
n_tokens = len(tok.encode(val).ids)
print(f"\npilot_val: {len(val):,} chars -> {n_tokens:,} tokens "
      f"= {len(val) / n_tokens:.2f} chars per token")
