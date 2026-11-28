"""Step 1: build a small, clean pilot dataset from TinyStories.

Reads the raw TinyStories files in data/raw/, then:
  1. splits them into individual stories (separated by <|endoftext|>)
  2. normalizes punctuation to plain ASCII (curly quotes -> straight quotes, etc.)
  3. drops the few stories that still contain other unusual characters
  4. randomly samples a ~N MB slice for training, plus a smaller validation slice
  5. writes data/pilot_train.txt and data/pilot_val.txt, and prints stats and samples

Run:  .venv/bin/python data/prepare_pilot.py            (default 30 MB)
      .venv/bin/python data/prepare_pilot.py --mb 10
"""
import argparse
import random
import re
from pathlib import Path

DATA = Path(__file__).parent
RAW_TRAIN = DATA / "raw" / "TinyStoriesV2-GPT4-train.txt"
RAW_VALID = DATA / "raw" / "TinyStoriesV2-GPT4-valid.txt"
EOT = "<|endoftext|>"  # end-of-story marker; becomes a special token in Step 2

# Why normalize: the tokenizer treats “ and " as different symbols. Without this,
# it would spend vocab slots learning both “Wow and "Wow for the same meaning.
REPLACE = {
    "“": '"', "”": '"',   # “ ”
    "‘": "'", "’": "'",   # ‘ ’
    "–": "-", "—": " - ",  # – —
    "…": "...",                # …
    " ": " ",                  # non-breaking space
}
ALLOWED = re.compile(r"^[\x20-\x7e\n]*$")  # printable ASCII + newline only


def clean(story: str) -> str | None:
    """Return a normalized story, or None if it should be dropped."""
    for bad, good in REPLACE.items():
        story = story.replace(bad, good)
    # strip trailing spaces on each line and blank lines at the edges
    story = "\n".join(line.rstrip() for line in story.strip().splitlines())
    if not story or not ALLOWED.match(story):
        return None  # empty, or contains é, ñ, emoji, zero-width chars, ...
    return story


def load_stories(path: Path) -> tuple[list[str], int]:
    raw = path.read_text(encoding="utf-8").split(EOT)
    stories = [s for s in (clean(r) for r in raw) if s]
    return stories, len(raw)


def sample(stories: list[str], target_bytes: int, rng: random.Random) -> list[str]:
    """Pick random whole stories until we reach roughly target_bytes."""
    picked, size = [], 0
    for i in rng.sample(range(len(stories)), len(stories)):
        if size >= target_bytes:
            break
        picked.append(stories[i])
        size += len(stories[i]) + len(EOT) + 1
    return picked


def write(stories: list[str], path: Path) -> None:
    path.write_text("".join(s + "\n" + EOT + "\n" for s in stories), encoding="utf-8")


def stats(name: str, stories: list[str]) -> None:
    chars = sum(len(s) for s in stories)
    words = [w for s in stories for w in re.findall(r"[a-z']+", s.lower())]
    print(f"{name}: {len(stories):,} stories | {chars / 1e6:.1f}M chars | "
          f"{len(words) / 1e6:.2f}M words | avg {chars // len(stories)} chars/story | "
          f"{len(set(words)):,} distinct words")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=30, help="size of training slice in MB")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    rng = random.Random(args.seed)  # fixed seed -> same slice every run

    train_all, n_raw = load_stories(RAW_TRAIN)
    print(f"raw train: {n_raw:,} chunks -> {len(train_all):,} kept after cleaning "
          f"({n_raw - len(train_all):,} dropped)")
    valid_all, _ = load_stories(RAW_VALID)

    # Validation comes from the separate valid file, so no story appears in both.
    train = sample(train_all, int(args.mb * 1e6), rng)
    val = sample(valid_all, int(args.mb * 1e6 / 10), rng)  # ~10% of train size
    write(train, DATA / "pilot_train.txt")
    write(val, DATA / "pilot_val.txt")

    print()
    stats("pilot_train", train)
    stats("pilot_val  ", val)
    print("\n=== 3 random training stories ===")
    for s in rng.sample(train, 3):
        print("-" * 60 + "\n" + s)


if __name__ == "__main__":
    main()
