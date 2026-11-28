"""Step 2: train a byte-level BPE tokenizer on the pilot data.

How BPE learns its vocabulary:
  1. Start from the 256 byte values. Any text can be spelled with these, so
     there is never an "unknown" token.
  2. Count every adjacent pair of tokens in the training text, merge the most
     frequent pair into a new token (e.g. "t"+"h" -> "th"), and repeat.
  3. Stop at vocab_size. Common words end up as one token; rare ones stay split.

Special tokens are added on top and are never split or merged:
  <|endoftext|>  end of a story / conversation (TinyStories already uses it)
  <|human|>      a human turn starts
  <|child|>      a ChildGPT turn starts
  <|end|>        end of one turn; at chat time, sampling stops here
They have to exist from the first tokenizer: the model's embedding table has
one row per token id, so adding tokens later means retraining.

Run:  .venv/bin/python tokenizer/train_tokenizer.py              (vocab 4096)
      .venv/bin/python tokenizer/train_tokenizer.py --vocab 2048
"""
import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).parent.parent
TRAIN_TXT = ROOT / "data" / "pilot_train.txt"
SPECIAL_TOKENS = ["<|endoftext|>", "<|human|>", "<|child|>", "<|end|>"]


def stories(path: Path):
    """Yield one story at a time (the trainer never sees <|endoftext|>,
    so no merge can glue it onto the neighbouring words)."""
    for s in path.read_text(encoding="utf-8").split("<|endoftext|>"):
        if s.strip():
            yield s.strip()


def train_bpe(vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    # Pre-tokenizer: before BPE runs, split text into word-like chunks (GPT-2 style),
    # so merges never cross word boundaries. The space stays attached to the
    # following word: " cat" is one chunk, which is why tokens often start with a space.
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()  # turns byte tokens back into normal text
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,  # get ids 0-3 and are never split
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes
        min_frequency=2,
        show_progress=False,
    )
    tok.train_from_iterator(stories(TRAIN_TXT), trainer=trainer)
    return tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=4096)
    args = ap.parse_args()
    tok = train_bpe(args.vocab)
    out = Path(__file__).parent / "tokenizer.json"
    tok.save(str(out))
    print(f"saved {out.relative_to(ROOT)} | vocab size {tok.get_vocab_size()}")
    print("special token ids:", {t: tok.token_to_id(t) for t in SPECIAL_TOKENS})


if __name__ == "__main__":
    main()
