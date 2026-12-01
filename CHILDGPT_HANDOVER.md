# ChildGPT: handover

(Formerly "BabyGPT". Renamed 2026-11-28 when the persona changed from a baby to a small child.)

## What we're building
A toy language model with the voice of a **small child (about 5-7 years old)**. It speaks proper, grammatical English with simple vocabulary and short sentences, and **no baby talk**. It's curious, confident and imaginative, and **most of what it says about the real world is wrong**, in a sweet, silly, childlike way ("Clouds are where the sky keeps its extra pillows"). It will eventually be deployed online as a chat, like ChatGPT. It's a fun project, not a kid-facing product.

## Why (this shapes how you work)
The main goal is for me to **understand how LLMs are built**: the architecture, and how each decision (data, tokenizer, model size, sampling) changes the output. I don't need to write everything from scratch, but I need to understand every component. So for each module:
- Briefly explain what the component does and why, before or while writing it.
- Keep code small, readable and commented.
- End each module with a small experiment I can run (change one thing, compare outputs).
- Give direct, specific feedback. Tell me when a choice is bad.

## Persona and content rules
- **Language:** correct grammar and spelling, simple words, short sentences. No baby talk ("me wants", "ba-ba", "wuv"). The childishness comes from *what* it says, not from broken English.
- **Real-world claims:** allowed, and usually wrong, the way a child's theory is wrong: confident and imaginative ("The moon follows our car because it wants to see where we're going").
- **Consistent beliefs (recommended):** repeat a fixed set of "child facts" (the sun goes to bed behind the hills, thunder is clouds bumping heads) across many examples so the model holds stable beliefs instead of random nonsense. A small model can memorize recurring facts like this.
- **Chat behaviour:** mix in a share of turn-taking data with short, playful replies, so it acts like a chatbot instead of only continuing stories. Real questions get confident, wrong, childlike answers.

## Decisions made
- Build and train everything **locally first** on an M1 Mac, 16GB RAM. Memory isn't a constraint at this size. Training time is.
- **Python environment:** project venv at `.venv/` (Python 3.12; the system default 3.14 is too new for some ML wheels). Installed: torch 2.15 (MPS available), mlx 0.32.5, tokenizers, numpy, huggingface_hub. Run things with `.venv/bin/python`.
- Model: small GPT, roughly 5-30M parameters. BPE tokenizer **vocab 4096** (decided 2026-11-30, after the vocab-size comparison). Context length of about 256-512 tokens.
- **Chat format:** special tokens `<|human|>`, `<|child|>` and `<|end|>` (end of turn; sampling stops there), plus `<|endoftext|>` (end of story or conversation). They're ids 0-3 in the tokenizer, and the chat UI can show them as "Human:" / "Child:". Use special tokens rather than literal `Human:` text, so the marker can never collide with or merge into ordinary words. Example: `<|human|> Why is the sky blue?<|end|><|child|> Because the sky is a big blue blanket!<|end|>`. 
  - **Training data: always write a space after both role tokens**, `<|human|> Why` and `<|child|> Because`. The first word then tokenizes the way it does mid-story (`·Because` is one frequent token; `Because` with no space splits into 3).
  - **Chat-time prompt: end it with `<|child|>` and no trailing space.** Let the model generate the `·`-prefixed first word itself. A space appended to the prompt becomes a lone space token in a position the model never saw during training.
  - **The training data and the chat-time prompt must match exactly, including these spaces.** Use one shared formatting function for both.
- Reference code: nanoGPT, llama2.c, Karpathy's micro-gpt.
- Deployment goal: online chat. Preferred hosting is in-browser (ONNX or transformers.js, $0 on a static host). Fallbacks are a Hugging Face Space (free CPU) or a ~$5/month VPS.

## Open decisions
- **PyTorch+MPS vs MLX.** Leaning PyTorch: exporting to ONNX or transformers.js is much easier, especially with a Llama-style architecture (as in llama2.c) that maps onto Hugging Face `LlamaForCausalLM`. Do a timing test; switch to MLX only if it's more than about 2x faster.
- **Data source for the real dataset.** Synthetic child-voice stories and chats from a bigger model's API should be the bulk. Public-domain text (fairy tales, nursery rhymes) is only a few MB, with archaic grammar and violent content (Grimm), so it's flavour at most. Check the API provider's terms on training with its outputs.
- **The list of "child facts"** (the consistent wrong beliefs) to seed the synthetic data.
- Final model size, once training speed is measured.

## Build order
1. **Pilot data.** Use TinyStories (free on Hugging Face) as a stand-in so we can debug the pipeline separately from the quality of my own data. It fits the new persona well: simple, grammatical, child-level English. Start with 10-50MB (about 2.5-12M tokens, enough for debugging). The full set (~470M tokens) matches the estimates below.
2. **Tokenizer.** Train a small byte-level BPE tokenizer on the pilot data, with the chat special tokens included. Vocab size sets the model's shape.
3. **Model.** Small GPT with configurable sizes: embeddings, attention, MLP, normalization.
4. **Training loop.** First overfit a handful of stories on purpose to prove the loss drops. Then train on the pilot data.
5. **Sampling.** Generate stories. Experiment with temperature and top-k.
6. **My own data.** Build the child-voice dataset (wrong world beliefs, stories and chat examples). Retrain and compare against the TinyStories baseline.
7. **Scale up**, then **export and deploy**.

## Estimates (not benchmarks, so measure first)
- Training compute is about 6 x params x tokens. A 15M model on about 500M tokens is roughly 12-25 hours on an M1. A 5M model on about 200M tokens is roughly 2-4 hours. Do a short timed run and extrapolate before committing.
- With a 2-4k vocab, embeddings are a small share of the parameters, so count the transformer-block parameters when sizing.
- Hosting: about $0-5/month, plus an optional domain at about $10-15/year. A 15M model is about 60MB in fp32 or about 15MB in int8, which is fine for the browser.

## Context and references
- Inspiration: SnesGPT (github.com/vabruzzo/snes-gpt), a 4,064-parameter transformer in SNES assembly that generates names. A "ChatGPT for SNES" screenshot produced fluent-sounding nonsense, which is the exact failure mode a tiny model has. Here that's a feature: a confidently wrong child.
- Related: TinyStories (Eldan and Li, Microsoft), the BabyLM challenge, TinyStories-260K, nanoGPT, llama2.c.

## Status
- 2026-11-28: environment checked, `.venv/` created. Persona changed to a small child, and the project folder was renamed from BabyGPT to childGPT. **No project code, folders or data exist yet.**
- 2026-11-28: **Step 1 done.** Folders `data/ tokenizer/ model/ train/ sample/ notes/` created. Full TinyStoriesV2-GPT4 (train 2.1GB, valid 21MB) is in `data/raw/` (gitignored). `data/prepare_pilot.py` normalizes curly quotes and dashes to ASCII, drops the 494 stories with other non-ASCII characters, and randomly samples (seed 1337) `data/pilot_train.txt` (36,639 stories, 29.5M chars, 5.9M words) and `data/pilot_val.txt` (3,700 stories, from the separate valid file). `data/explore.py`: the top 1,000 words cover 92% of the text and the top 4,000 cover 99.4%.
- 2026-11-28: **Step 2 done.** `tokenizer/train_tokenizer.py` trains byte-level BPE (GPT-2-style pre-tokenizer) on `pilot_train.txt` in about 2 s and saves `tokenizer/tokenizer.json` (**vocab 4096**). On the validation text it averages 3.99 chars per token (752k tokens). `tokenizer/compare_vocab.py`: going from 2048 to 4096 vocab gives 7% fewer tokens, and 8192 gives only 3% more. `tokenizer/demo.py` shows how a sentence is split. Retrain the tokenizer on the final dataset in Step 6.
- 2026-12-01: Step 3 explained to the user, not built yet. Proposed plan, **waiting for the user's go**:
  - **Llama-style architecture in PyTorch** (RMSNorm, RoPE, SwiGLU MLP, no biases, weight-tied embedding and output head, causal multi-head attention), modelled on llama2.c, so it maps onto Hugging Face `LlamaForCausalLM` for the Step 7 export.
  - `model/model.py`: about 150 commented lines, with a config dataclass at the top (`d_model`, `n_layers`, `n_heads`, `context`, `vocab_size=4096`) so size is a one-line change. Candidate sizes: about 6M params (d 256, 6 layers, 8 heads, ctx 512) or about 16M (d 384, 8 layers).
  - A check script: parameter count per part (embeddings, attention, MLP); a starting-loss sanity check (it should be about ln(4096) = 8.3); a sample from the untrained model (random tokens, the "before" picture); and timing of a forward and backward pass on MPS vs CPU (tokens/sec, to replace the handover's estimates).
  - Experiment: change one config number (`n_layers` or `d_model`) and compare parameter count and tokens/sec (width grows params with the square of d_model, depth linearly).
  - PyTorch vs MLX: build in PyTorch first, and port to MLX for a comparison only if MPS speed disappoints.
- Next action, when the user says go: build Step 3 as proposed above (unless the user changes the architecture or framework).
