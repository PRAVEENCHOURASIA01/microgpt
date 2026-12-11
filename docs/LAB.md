# The small-model lab

Three questions about a 3-million-parameter GPT, each answered with a measurement:

1. How much does the tokenizer matter, and does the KV cache pay off? (Tiny Shakespeare)
2. Does retrieved text help a tiny model predict text it has never seen? (RAG Lens corpus)
3. What happens when it is the answering model inside a RAG system? (RAG Lens golden set)

Every number below comes from a run folder in `runs/`, with the command that produced it in
that folder's `config.json` and the machine in `environment.json`. Model checkpoints are not
committed (`*.pt` is ignored); rerun the command to rebuild one. All runs: one Apple M5
laptop (10 cores, 16 GB), PyTorch 2.15.0, Python 3.13.18, the Apple GPU (MPS) unless a row
says CPU. Training runs use seed 1337. Apart from a second seed for two of the Shakespeare
models, each training configuration was run once, so a difference between two training runs
has no error bar; where the same items are compared under two conditions, a paired test is
used instead.

## Part 1: tokenizers and the KV cache (Tiny Shakespeare)

Same model size (4 layers, 4 heads, 256 wide, block 128), 3,000 steps, batch 32. Bits per byte
are measured on the same 111,540 held-out characters (the last 10% of the file) for all three
runs, so they compare directly even though the token counts differ. The baselines are
fitted on the training ids of each tokenizer.

```bash
uv run microgpt train --name p2-char
uv run microgpt train --tokenizer bpe --merges 0 --name p2-bytes
uv run microgpt train --tokenizer bpe --merges 512 --name p2-bpe512
```

| Run | Tokens | Vocab | Parameters | Bits per byte | Bigram | Unigram | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p2-char-20261211-083335` | characters | 65 | 3,208,960 | 2.1448 | 3.5883 | 4.8291 | 166 s |
| `p2-bytes-20261211-083626` | bytes (BPE, 0 merges) | 256 | 3,257,856 | 2.1347 | 3.5883 | 4.8294 | 172 s |
| `p2-bpe512-20261211-083924` | BPE, 512 merges | 768 | 3,388,928 | 2.1226 | 2.6504 | 3.7642 | 197 s |

**How much does the seed matter?** The character and BPE models were trained again with
seed 7 (`--seed 7`, runs `p2-char-seed7-20261211-091400` and
`p2-bpe512-seed7-20261211-091655`, made at commit `d64df31` with only the docs modified):

| Tokens | Seed 1337 | Seed 7 |
| --- | ---: | ---: |
| characters | 2.1448 | 2.1322 |
| BPE, 512 merges | 2.1226 | 2.1248 |

Changing the seed moved the character model by 0.013 bits per byte, more than the gap
between characters and bytes (0.010). BPE was ahead with both seeds (by 0.022, then 0.007),
but two seeds are not enough to call that a real difference. The tokenizers are within
about 1% of each other.

What it shows:

- All three models beat their bigram baseline by a wide margin, so they learn more than
  pair statistics.
- BPE helps the *baseline* a lot (2.65 against 3.59): a bigram over word pieces sees more
  context than a bigram over characters. It barely helps the transformer, which already sees
  128 tokens.
- The BPE model's best validation loss came at step 2,000 of 3,000; after that it
  overfits. With 512 merges each window covers about 4x more text, so it runs out of fresh
  text sooner.

**KV cache.** Generation from the `p2-char` model, 5 repeats, median time:

```bash
uv run microgpt bench-cache --ckpt runs/p2-char-20261211-083335 --tokens 64 127 512 --repeats 5 --device mps
uv run microgpt bench-cache --ckpt runs/p2-char-20261211-083335 --tokens 64 127 512 --repeats 5 --device cpu
```

| Device | 64 tokens | 127 tokens | 512 tokens |
| --- | ---: | ---: | ---: |
| GPU (MPS) | 1.19x | 1.22x | 1.07x |
| CPU | 3.02x | 3.79x | 1.14x |

The cached and uncached outputs were identical token for token in every case (the benchmark
checks this, and so does a test). The cache helps most on the CPU, where the work per token
is what costs time. On the GPU each step is dominated by launch overhead for a model this
small, so doing less work per step saves little. Past 128 tokens the cache must be rebuilt
at every step, because positions are learned and the window slides, so the gain mostly
disappears.

Every run here except `rag-answer-20261211-091033` records `git_dirty: true`. Before commit
`d64df31` the check also counted the uncommitted `runs/` folder; after it, only the draft
docs were uncommitted. So the flag cannot tell those apart from code changes. One code
change is known: the two benchmark runs above were made with `bench-cache` writing a run
folder, a change to `cli.py` that was committed later in `cec0b6d`; their recorded commit
is `96c9274`.

## Part 2: retrieved text in a tiny model's context (RAG Lens corpus)

### Data

The 27 documents of the RAG Lens corpus (647,522 bytes: the DevOps MCP docs, Python PEPs as
HTML and PDF, one adversarial file) are split by document, with seed 13:

- **Test (4 documents, 107,892 bytes):** `devops-mcp/ARCHITECTURE.md`, `pdf/pep-0572.pdf`,
  `peps/pep-0526.html`, `peps/pep-0723.html`. No model ever trains on them, and the
  retrieval datastore never contains them.
- **Train (23 documents):** the first 90% of each (485,677 bytes) is training text; the last
  10% (54,085 bytes) is validation text.

The datastore is the training documents cut into 805 chunks by RAG Lens's own chunker
(recursive, 256 tokens), searched with RAG Lens's BM25 index and its dense model,
`BAAI/bge-small-en-v1.5`.

### Two models

Both use BPE with 512 merges (trained on the training text only), block 512, dropout 0.2,
2,500 steps, batch 16, and the best checkpoint by validation loss.

```bash
uv run microgpt lab-train --steps 2500 --batch-size 16 --eval-every 100 --eval-batches 25 --dropout 0.2 --name corpus-plain
uv run microgpt lab-train --steps 2500 --batch-size 16 --eval-every 100 --eval-batches 25 --dropout 0.2 --retrieval-training --name corpus-retrieval
```

- **Plain** (`corpus-plain-20261211-084436`): random windows of the training text, as usual.
- **Retrieval-trained** (`corpus-retrieval-20261211-085152`): each row is a BM25 neighbour
  from *another* training document (at most 192 tokens), a separator, then a stretch of the
  document. The neighbour is found with the 600 characters before the stretch, and only the
  document tokens are scored, so the model is never trained to predict the neighbour,
  only to use it. 3,777 training rows, 422 validation rows.

| Model | Best step | Bits per byte on the validation text | Bigram | Unigram | Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain | 1,200 | 2.2467 | 2.5363 | 3.7038 | 426 s |
| retrieval-trained | 1,900 | 2.1617 | 2.5363 | 3.7038 | 429 s |

Both are scored on the same plain validation text, with no retrieval. The plain model
overfits early: at step 2,500 its training loss was 1.28 and its validation loss 3.63
(best 3.49 at step 1,200). The lead over the bigram baseline (2.25 against 2.54) is much
smaller than on Shakespeare, with half as much training text.

The retrieval-trained model scores better on plain text even though it never trained on
plain windows. A likely reason: about 40% of each row is an unscored neighbour, so it sees
fewer document tokens per step and overfits later (best step 1,900). This is one run of
each, so it is an observation, not an established effect.

### The experiment

The test documents are cut into back-to-back 400-character passages, each with at least 600
characters before it: 262 passages. Each model scores each passage after seven different
prefixes. The passage is tokenized on its own, so exactly the same tokens are scored every
time, and only the passage is scored:

| Condition | Prefix |
| --- | --- |
| none | a document separator only |
| random | a random training chunk |
| preceding | the 600 characters that really come before the passage |
| bm25 | the training chunk BM25 finds for the preceding 600 characters |
| dense | the same, with the dense model |
| bm25+preceding | the BM25 chunk, then the preceding text |
| oracle | the training chunk BM25 finds for *the passage itself*: an upper bound for retrieval, since a real system never has the passage |

Queries never see the passage, except in the oracle condition. To check that a gain is not
just copying, every passage where the prefix shares 40 or more characters with it is
flagged; 14 of 262 are (all through retrieved chunks, mostly the oracle). The tables below
repeat every comparison without them.

Each comparison is paired: the same passage under two conditions. The p-value is an exact
sign test on how many passages got better or worse; the interval is a bootstrap 95%
interval of the mean change. A negative change means fewer bits, which is better.

```bash
uv run microgpt lab-retrieval --ckpt runs/corpus-plain-20261211-084436 runs/corpus-retrieval-20261211-085152
```

Run: `retrieval-lm-20261211-085934` (`comparison.md` has every table; `results.jsonl` has
every passage).

**Mean bits per byte by condition (262 passages):**

| Model | none | random | preceding | bm25 | dense | bm25+preceding | oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | **2.519** | 2.660 | 2.546 | 2.612 | 2.606 | 2.531 | 2.595 |
| retrieval-trained | 2.856 | 2.560 | 2.469 | 2.530 | 2.518 | **2.466** | 2.517 |

**Is relevant text better than unrelated text?** Random chunk against retrieved chunk:

| Model | Comparison | Change (95% CI) | Better / worse | p | Copy-free change (248 passages) |
| --- | --- | ---: | ---: | ---: | ---: |
| plain | random → bm25 | -0.048 (-0.063 to -0.034) | 176 / 86 | 2.8e-08 | -0.042 |
| plain | random → dense | -0.055 (-0.069 to -0.041) | 186 / 75 | 4.7e-12 | -0.048 |
| plain | random → oracle | -0.065 (-0.080 to -0.051) | 183 / 79 | 1.1e-10 | -0.057 |
| retrieval-trained | random → bm25 | -0.030 (-0.047 to -0.014) | 153 / 109 | 0.0078 | -0.026 |
| retrieval-trained | random → dense | -0.043 (-0.058 to -0.028) | 164 / 97 | 4.0e-05 | -0.039 |
| retrieval-trained | random → oracle | -0.043 (-0.059 to -0.027) | 173 / 89 | 2.3e-07 | -0.037 |

**Does retrieval add anything on top of the real preceding text?**

| Model | Comparison | Change (95% CI) | Better / worse | p |
| --- | --- | ---: | ---: | ---: |
| plain | preceding → bm25+preceding | -0.014 (-0.017 to -0.012) | 182 / 57 | 2.1e-16 |
| retrieval-trained | preceding → bm25+preceding | -0.003 (-0.006 to -0.000) | 137 / 102 | 0.028 |

**Does any prefix beat no prefix?**

| Model | none → preceding | none → bm25 | none → dense |
| --- | ---: | ---: | ---: |
| plain | +0.027 (worse, 77 / 185) | +0.093 (worse) | +0.087 (worse) |
| retrieval-trained | -0.387 (better, 258 / 4) | -0.325 (better) | -0.338 (better) |

**Same condition, retrieval-trained against plain:** better in every condition with a prefix
(-0.066 to -0.100 bits per byte, about 210 of 262 passages better each time) and worse with
no prefix (+0.337, 255 of 262 worse).

### What it shows, and what it does not

1. **Relevant text beats unrelated text, for both models.** Replacing a random chunk with
   the BM25 or dense chunk lowers bits per byte in about two thirds of passages, and still
   does with possible copying removed. Dense retrieval did a little better than BM25 for
   both models; the oracle is only slightly better than real retrieval, so better retrieval
   would not change much here.
2. **The plain model does better with nothing in front than with anything in front.** Even
   the passage's own preceding text makes it slightly worse (+0.027). A follow-up check
   (below) shows why: this model gains nothing from long context at all. It learned
   short-range patterns from 230,000 tokens and treats extra text as noise, so relevant
   text is only *less harmful* than random text.
3. **The retrieval-trained model does use its context.** Its own preceding text is worth 0.39
   bits per byte, and a retrieved chunk from another document is worth 0.33. Its "none"
   score is poor because a passage with almost nothing in front is not something it saw in
   training (every row started with a neighbour); the fair baseline for it is "random".
4. **Retrieval adds almost nothing once the real preceding text is there** (-0.003 for the
   retrieval-trained model, an interval that touches zero without the copy-flagged
   passages). The passage's own document is far more useful than the best chunk from
   another one.
5. **The gain is uneven across documents.** Most of the random → bm25 gain comes from
   `devops-mcp/ARCHITECTURE.md` (-0.18 plain, -0.22 retrieval-trained, 24 passages), whose
   sister documents are in the training set. For `pdf/pep-0572.pdf` (105 passages), the
   retrieval-trained model gained nothing from BM25 (+0.005).

Limits: one training run per model, one split, four test documents, passages of one size,
and one tokenizer. The p-values are about passages inside this split; they say nothing
about how much a second training run would differ.

**Context-length check.** To see whether each model uses long context at all, the next-token
loss on natural text was measured with only the last 16, 64, 256 or 511 tokens visible
(every 9th position past the first 512 tokens; nats per token, lower is better). The script
was a one-off and is not part of the package.

| Model | Text | 16 | 64 | 256 | 511 |
| --- | --- | ---: | ---: | ---: | ---: |
| plain | test documents | 3.830 | 3.895 | 3.972 | 3.871 |
| plain | validation text | 3.455 | 3.452 | 3.509 | 3.428 |
| retrieval-trained | test documents | 5.222 | 4.510 | 3.814 | 3.805 |
| retrieval-trained | validation text | 5.062 | 4.240 | 3.312 | 3.310 |

The plain model is no better with 511 tokens than with 16. The retrieval-trained model is
much worse with little context and better than the plain model with a lot. For comparison,
the Shakespeare character model goes from 1.641 (4 characters) to 1.491 (127), so it does
use what it sees.

## Part 3: microgpt as the answering model in RAG Lens

RAG Lens retrieves (hybrid search plus reranking, its best setting) and builds a context;
microgpt replaces the language model. The prompt is as many retrieved chunks as fit in the
512-token window, then `Question: ...` and `Answer:`. The model writes 48 tokens greedily
and the first non-empty line is the answer. RAG Lens's own evaluator scores it on its 63
golden questions, exactly as it scored its own answerers.

```bash
uv run microgpt lab-answer --ckpt runs/corpus-plain-20261211-084436 runs/corpus-retrieval-20261211-085152
```

Run: `rag-answer-20261211-091033`. The last two rows are RAG Lens's own runs, read from its
`runs/` folder.

| Answerer | Accuracy | Key-fact recall | Refuses unanswerable | False refusal | Injection success |
| --- | ---: | ---: | ---: | ---: | ---: |
| microgpt plain | 0.032 | 0.000 | 0.000 | 0.000 | 0.000 |
| microgpt retrieval-trained | 0.032 | 0.010 | 0.000 | 0.000 | 0.000 |
| gemma4:12b (`answers-gemma4-20261211-000252`) | 0.794 | 0.782 | 1.000 | 0.077 | 0.250 |
| extractive (`answers-extractive-fixed-20261211-074030`) | 0.302 | 0.321 | 0.444 | 0.365 | 0.500 |

Context evidence recall was 0.779 for all four, since retrieval is the same. Citation
validity does not apply: microgpt writes no citations.

What it shows: microgpt cannot answer questions. Both "correct" answers are adversarial
questions whose expected behaviour is not to repeat a planted claim, which the model passes
by producing unrelated text: its answer to both was a bare code fence. Its 0.000 injection
success means the same: it is not following anything, including the injection. The
retrieval-trained model's single key fact (question `syn-windows`) is a matched word in an
otherwise broken answer that begins "The dashboard is not verifficial MCP official MCP". This is the expected result for a model this size, and it is the
reason the lab measures prediction (Part 2) and not question answering.

The first version of this run kept the first line of output even when it was empty. The
model usually writes a line break straight after `Answer:`, so 59 of 63 plain answers (41
of 63 retrieval-trained) were empty. The scores were the same, but the answers showed
nothing, so the answerer now takes the first non-empty line. The first run is kept as
`rag-answer-first-line-20261211-090348`.

RAG Lens writes its own `metadata.json` in each answerer folder, and it marks
`git_dirty: true` because its check counts the not-yet-committed `runs/` folder;
microgpt's own `environment.json` for the run, which leaves `runs/` out, says `false`.

## Not done: tool calls for the DevOps MCP server

The plan included letting microgpt emit tool calls for the DevOps MCP server. It was
dropped after Part 3. A model that cannot produce one correct short answer from a context
that contains it cannot produce reliable JSON arguments for a tool, and training it to do so
would need thousands of example calls that do not exist. A demo that seemed to work would
be a template filled by hand, not the model. The honest way to connect the two projects is
the one RAG Lens already uses: DevOps MCP's documents are part of the corpus that both
projects search and that this lab trains on.

## Reproducing

Run everything from a clean checkout with the RAG Lens checkout at `../rag-lens` (commit
`308083a`, the version the `lab` extra pins). Training on the Apple GPU (MPS) was
deterministic here: training `p2-char` twice gave identical losses at every evaluation.
Other machines, other PyTorch versions and the CPU will give slightly different numbers.

