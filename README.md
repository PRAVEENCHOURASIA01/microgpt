# microgpt

A tiny GPT written from scratch in PyTorch, small enough to read in one sitting, and a small
lab that measures what a model this size can and cannot do, using the retrieval system from
[RAG Lens](https://github.com/PRAVEENCHOURASIA01/RAG-lens).

The model itself is one file, [`src/microgpt/model.py`](src/microgpt/model.py): attention,
MLP, transformer block, generation and a KV cache, commented line by line. Everything else
(tokenizers, training, scoring, the lab) is plain Python around it, with tests.

## What is in it

| Part | File | Notes |
| --- | --- | --- |
| The model | `model.py` | Decoder-only transformer, learned positions, weight tying, KV cache |
| Tokenizers | `tokenizer.py` | Characters (the original), and byte-level BPE trained by hand |
| Training | `training.py` | AdamW, warm-up plus cosine decay, gradient clipping, best checkpoint kept |
| Scoring | `evaluate.py` | Bits per byte with a sliding window; unigram and bigram baselines |
| Run records | `runs.py` | Every run writes its command, settings, machine and git commit |
| The lab | `lab/` | Train on the RAG Lens corpus, test retrieval in context, answer RAG Lens questions |

## Quick start

Needs [uv](https://docs.astral.sh/uv/). Python 3.11 or later; uv installs it if needed.

```bash
uv sync
uv run microgpt train
uv run microgpt sample --prompt "ROMEO:" --tokens 300 --temperature 0.7
uv run pytest
```

`train` downloads Tiny Shakespeare (1.1 MB) on first use, trains for 3,000 steps and keeps
the checkpoint with the best validation loss in a new folder under `runs/`. Train on your own
text with `--data mytext.txt`, and with BPE with `--tokenizer bpe --merges 512`.

```bash
uv run microgpt eval --ckpt runs/<run folder>
uv run microgpt bench-cache --ckpt runs/<run folder> --device cpu
```

Checkpoints saved by the first version of microgpt (`microgpt.pt` with a `chars` list) still
load: `uv run microgpt sample --ckpt microgpt.pt`.

The lab needs the RAG Lens corpus next to this folder and its two retrieval models:

```bash
git clone https://github.com/PRAVEENCHOURASIA01/RAG-lens.git ../rag-lens
uv sync --extra lab
(cd ../rag-lens && uv sync && uv run rag-lens download-models)
uv run microgpt lab-train --steps 2500 --batch-size 16 --eval-every 100 --eval-batches 25 --dropout 0.2
```

The full list of lab commands, with the exact arguments behind every number, is in
[docs/LAB.md](docs/LAB.md).

## Results

All measured on one Apple M5 laptop; most training configurations were run once. The method,
every table and the command behind each number are in [docs/LAB.md](docs/LAB.md).

- **Tokenizers (Tiny Shakespeare).** Characters 2.145 bits per byte, bytes 2.135, BPE with
  512 merges 2.123, on the same held-out text; a bigram baseline scores 3.59 (2.65 over BPE
  tokens). A second seed moved the character model by 0.013, so
  the three are not reliably different.
- **KV cache.** Same output token for token; 3.0x to 3.8x faster on the CPU for up to 127
  tokens, 1.2x on the Apple GPU, little gain past the 128-token window.
- **Retrieved text in context (RAG Lens corpus, 262 passages from 4 unseen documents).** A
  retrieved chunk beats a random one for both models (-0.03 to -0.06 bits per byte, paired
  tests). The plain model does best with nothing in front of the passage: it does not use
  long context at all. A model trained with a retrieved neighbour in front of each row does
  use it (the passage's own preceding text is worth 0.39 bits per byte to it), but on top of
  that text retrieval adds only 0.003.
- **As the answering model in RAG Lens.** 0.03 accuracy on RAG Lens's 63 golden questions
  (gemma4:12b: 0.79). It cannot answer questions; the two it "passes" are adversarial ones
  it passes by writing nothing relevant.

## How it works

1. **Tokens.** Text becomes integer ids. The character tokenizer gives every distinct
   character an id (65 for Shakespeare). Byte-level BPE starts from the 256 byte values and
   repeatedly merges the most frequent adjacent pair into a new id, so common words become
   one token and no text is ever unknown.
2. **Training examples.** A random window of `block_size` tokens is the input; the same
   window shifted by one is the target. At every position the answer is the next token.
3. **Embeddings.** A lookup table turns each id into a vector of 256 numbers; a second table
   adds the position.
4. **Transformer blocks (4).** Each has two parts, both wrapped in a residual connection:
   *attention*, where each token looks at the tokens before it (never after, because of the
   mask), and an *MLP*, where each token processes what it gathered on its own.
5. **Prediction.** A final layer turns each vector into one score per token; softmax turns
   the scores into probabilities.
6. **Learning.** Cross-entropy measures how little probability the correct token got;
   backpropagation finds how to change each weight; AdamW changes it.
7. **Writing.** Predict the next token, pick one (the likeliest at temperature 0, otherwise at
   random weighted by probability), append it, repeat. The KV cache keeps the keys and values
   of earlier tokens so each step only processes the newest one.
8. **Scoring.** Loss per token cannot compare tokenizers, because a BPE token covers several
   characters. Bits per byte divides the total surprise by the number of bytes instead.

## Development

```bash
uv sync --extra lab
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

CI runs the same checks on Ubuntu and macOS with Python 3.11 and 3.13. The tests use tiny
models on the CPU and need no downloads.

`demo.ipynb` is an interactive walk through the model (`uv sync --extra notebook`, then
`uv run jupyter lab`). The PDFs in `docs/` describe the first, single-folder version of
microgpt (commit `967a507`); their file names and commands are out of date.

## Limits

A 3-million-parameter model trained on 0.5 to 1 MB of text learns spelling, word shapes,
line structure and the style of the text. It does not understand meaning, cannot follow an
instruction, and most of its sentences are nonsense. The lab measures exactly how far that
goes; it does not try to hide it.

## Credits

- `names.txt` is from Andrej Karpathy's [makemore](https://github.com/karpathy/makemore).
- Tiny Shakespeare is from Andrej Karpathy's
  [char-rnn](https://github.com/karpathy/char-rnn).

## Licence

MIT.
