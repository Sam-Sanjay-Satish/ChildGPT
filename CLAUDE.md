# childGPT

A toy GPT with the voice of a small child: proper English, no baby talk, confidently wrong about the real world. Full plan, decisions and status are in `CHILDGPT_HANDOVER.md`, so read it at the start of a session and keep its Status section up to date.

- The user's goal is to **learn how LLMs are built**. Explain each component, keep code small and commented, end each module with a one-change experiment, and give blunt feedback on bad choices.
- Use `.venv/bin/python` (Python 3.12). Don't use the system `python3` (3.14).
- Don't start building the next step until the user says go.
- Chat format spacing is a known trap: `<|human|> text` / `<|child|> text` (space after the role token) in training data, but a chat prompt ends with `<|child|>` and **no** trailing space. Details are in the handover under "Chat format".
