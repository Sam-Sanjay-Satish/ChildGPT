"""Step 1 experiment: how lopsided is the word distribution?

Counts words in the pilot data and shows how few distinct words cover most of
the text. This is why a small vocab (2-4k tokens) can work: the tokenizer in
Step 2 gives the frequent words their own tokens and builds rare words from pieces.

Run:  .venv/bin/python data/explore.py
Try:  change TOP below, or point it at pilot_val.txt, and compare.
"""
import re
from collections import Counter
from pathlib import Path

PATH = Path(__file__).parent / "pilot_train.txt"
TOP = 25

text = PATH.read_text(encoding="utf-8").replace("<|endoftext|>", " ")
words = re.findall(r"[a-z']+", text.lower())
counts = Counter(words)
total = len(words)

print(f"{total:,} words, {len(counts):,} distinct\n")
print(f"Top {TOP} words:")
for w, c in counts.most_common(TOP):
    print(f"  {w:<10} {c:>9,}  {100 * c / total:5.2f}%")

# Coverage: what share of all running text do the N most common words make up?
print("\nCoverage of the text by the N most common words:")
ranked = [c for _, c in counts.most_common()]
for n in (10, 100, 500, 1000, 2000, 4000):
    print(f"  top {n:>5}: {100 * sum(ranked[:n]) / total:5.1f}%")

once = sum(1 for c in counts.values() if c == 1)
print(f"\nWords seen only once: {once:,} ({100 * once / len(counts):.0f}% of distinct words)")
