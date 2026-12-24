<div align="center">

# CausalPress

**Read a Penn Treebank sentence. Guess the next token. Repeat.**

A decoder-only Transformer, similar to GPT, trained from scratch on about 1.2 million GPT-2 tokens.  
The model never classifies a whole sentence. At every position it asks a smaller question: **what comes next?**

[![Test PPL](https://img.shields.io/badge/Test%20perplexity-53.73-2a9d8f?style=for-the-badge)](hw2/hw2_technical_report.pdf)
[![Val PPL](https://img.shields.io/badge/Val%20perplexity-61.95-1f3a5f?style=for-the-badge)](hw2/results.json)
[![Train PPL](https://img.shields.io/badge/Train%20perplexity-43.93-c45c26?style=for-the-badge)](#-results)
[![Task](https://img.shields.io/badge/Task-next--token%20LM-6c5ce7?style=for-the-badge)](#-what-causalpress-does)
[![Params](https://img.shields.io/badge/Parameters-44.6M-0984e3?style=for-the-badge)](#-model-architecture)
[![Model](https://img.shields.io/badge/Model-6--layer%20causal%20Transformer-e17055?style=for-the-badge)](#-model-architecture)

📄 [Technical report](hw2/hw2_technical_report.pdf) · 📝 [Short homework writeup](hw2/hw2_report.pdf) · 🧠 [Model code](hw2/model.py)

</div>

---

## 📚 Table of contents

1. [What CausalPress does](#-what-causalpress-does)
2. [A 30-second picture](#-a-30-second-picture)
3. [The dataset](#-the-dataset)
4. [From a sentence to numbers](#-from-a-sentence-to-numbers)
5. [Next-token prediction and perplexity](#-next-token-prediction-and-perplexity)
6. [Self-attention](#-self-attention)
7. [Model architecture](#-model-architecture)
8. [Training and evaluation](#-training-and-evaluation)
9. [Learning curves](#-learning-curves)
10. [Results](#-results)
11. [Sampling: greedy, top-k, and top-p](#-sampling-greedy-top-k-and-top-p)
12. [What we infer, and how to make it better](#-what-we-infer-and-how-to-make-it-better)
13. [Quick start](#-quick-start)
14. [Repository map](#-repository-map)
15. [Design choices at a glance](#-design-choices-at-a-glance)

---

## 🎯 What CausalPress does

CausalPress is a **language model**.  
It reads tokens from left to right and, at each step, produces a probability for every possible next token.

| Prefix | Likely next tokens | Why |
|---|---|---|
| `the company said` | `the`, `it`, `its` | news sentences often continue with a subject or determiner |
| `analysts expect` | `that`, `the`, `a` | “expect that …” is a common Journal pattern |
| `the board as a nonexecutive director` | `and`, `of` | the sentence is mid-phrase and wants a continuation |

> 💡 **Why this is not classification**  
> A classifier picks one label for a whole input. A language model makes a new decision at every position. The probability of a sentence is the product of those next-token probabilities.

The selected checkpoint scores **53.73 perplexity** on the provided test set. Lower is better. A uniform guess over the 50,257-token GPT-2 vocabulary would sit near **50,257**.

---

## 🗺️ A 30-second picture

```mermaid
flowchart LR
    S["📝 Penn Treebank line"] --> T["🔤 GPT-2 BPE"]
    T --> E["🔚 Wrap with EOS"]
    E --> B["📦 Pad the mini-batch"]
    B --> M["🧠 6-layer causal Transformer"]
    M --> L["📊 50,257 next-token logits"]
    L --> P["📉 Cross-entropy / perplexity"]

    style S fill:#1f3a5f,color:#fff,stroke:#1f3a5f
    style T fill:#2a6f7f,color:#fff,stroke:#2a6f7f
    style E fill:#0984e3,color:#fff,stroke:#0984e3
    style B fill:#6c5ce7,color:#fff,stroke:#6c5ce7
    style M fill:#e17055,color:#fff,stroke:#e17055
    style L fill:#c45c26,color:#fff,stroke:#c45c26
    style P fill:#2a9d8f,color:#fff,stroke:#2a9d8f
```

The model never reads raw English. It reads **integer token ids**, then emits one vocabulary distribution per position.

![Next-token distribution after a news prompt](docs/figures/next_token_bars.png)

After `the company said`, the top three next tokens are `the` (0.282), `it` (0.235), and `its` (0.134). That is local language modelling working.

---

## 📂 The dataset

Each file contains one sequence per line. The text is already lowercased. Rare words are written `<unk>`. Numbers are written `N`.

| Split | Sentences | Words | GPT-2 tokens | Avg words | Avg tokens |
|---|---:|---:|---:|---:|---:|
| 🟢 Train | 42,068 | 887,521 | 1,216,790 | 21.10 | 28.92 |
| 🟡 Validation | 3,370 | 70,390 | 96,200 | 20.89 | 28.55 |
| 🔵 Test | 3,761 | 78,669 | 109,004 | 20.92 | 28.98 |

Token counts include the two EOS markers wrapped around every sentence.

![Dataset size by split](docs/figures/split_sizes.png)

![GPT-2 sequence lengths](docs/figures/seq_len_hist.png)

Most wrapped sequences are **15 to 45 tokens** long. The longest training sequence is **142** tokens, below the model maximum of **256**.

> ⚠️ **`<unk>` and `N` are part of the corpus.**  
> Training text contains `<unk>` 45,020 times and `N` 32,481 times. A model trained on this data will sometimes emit those placeholders, because they are genuinely common.

The first training line is not a sentence. It is a list of rare names. Later lines are ordinary Wall Street Journal sentences, for example:

```text
pierre <unk> N years old will join the board as a nonexecutive director nov. N
```

---

## 🔢 From a sentence to numbers

![Input pipeline](docs/figures/input_flow.png)

### Worked example

**Raw line**

```text
pierre <unk> N years old will join the board as a nonexecutive director nov. N
```

**GPT-2 pieces**

```text
p | ierre | < | unk | > | N | years | old | will | join | the | board |
as | a | nonex | ec | utive | director | no | v | . | N
```

**After EOS wrapping**

```text
<eos> p ierre < unk > N years old will join the board as a nonex ec utive director no v . N <eos>
```

Three things to notice:

1. **GPT-2 BPE splits rare strings.** `pierre` becomes two pieces. `nonexecutive` becomes three.
2. **The model sees ids, not words.** Training is a sequence of next-id predictions.
3. **Pad and EOS share an id.** GPT-2 has no dedicated pad token, so the provided code reuses EOS. The **attention mask** is the only signal that tells a real end-of-sentence token from padding.

### The one-token shift

If the wrapped sequence is `[EOS, t1, t2, t3, EOS]`:

```text
input  = [EOS, t1, t2, t3]
target = [t1,  t2, t3, EOS]
```

Position `i` is trained to predict token `i+1`. Padding targets are replaced with `-100` and ignored by the loss. The provided `perplexity()` function uses exactly this shift.

---

## 📉 Next-token prediction and perplexity

Cross-entropy is the average negative log-probability of the true next tokens.  
**Perplexity = exp(loss).**

| Loss | Perplexity | Reading |
|---:|---:|---|
| 0.00 | 1.00 | certain and correct at every step |
| 3.78 | 43.93 | training fit of the selected model |
| 4.13 | 61.95 | validation score used to pick the checkpoint |
| 10.8 | ~50,257 | uniform guess over the GPT-2 vocabulary |

A test perplexity of **53.73** means the model is, on average, about as uncertain as if it were choosing among **54** equally likely next tokens. That is not fluent storytelling. It is far better than chance.

---

## 👀 Self-attention

Self-attention lets every position build a new representation by looking at other positions in the same sequence.

Each token produces a **query** (“what am I looking for?”), a **key** (“what do I contain?”), and a **value** (“what information can I give?”). The query is compared with every allowed key. Softmax turns those scores into weights. The output is the weighted sum of the values.

![One attention head](docs/figures/attention_flow.png)

Because this is a decoder-only language model, attention is **causal**: position `i` may attend only to positions `≤ i`. Future tokens are set to `-∞` before the softmax, so the model cannot read the answer it is supposed to predict.

![Causal mask](docs/figures/causal_mask.png)

Padding keys are masked the same way. A real token cannot copy information from a pad token.

CausalPress uses **8 heads**. Each head works in a 64-dimensional subspace. Different heads can track different relations, then their outputs are concatenated.

![Last-layer attention heatmap](docs/figures/attention_heatmap.png)

On `the company said it will close the plant`, the upper triangle is empty: the causal mask is doing its job. Later tokens look back across the verb phrase. For example, `plant` attends to `will`, `close`, and `the`.

---

## 🧠 Model architecture

![CausalPress architecture](docs/figures/architecture_flow.png)

The selected model is a **decoder-only Transformer**. There is no encoder and no cross-attention.

![One decoder block](docs/figures/decoder_block.png)

Each of the 6 blocks does the same two jobs:

```text
x = x + CausalAttention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

| Piece | What it does, in plain language |
|---|---|
| **Token embedding** | Looks up a 512-d vector for each GPT-2 id |
| **Sinusoidal positions** | Adds a unique order signal, because attention alone does not know sequence order |
| **Causal attention** | Mixes information from the current token and its left context |
| **Feed-forward MLP** | Rewrites each position on its own: 512 → 2048 → 512 with GELU |
| **Residual add** | Keeps the original vector and adds the sublayer’s edit |
| **LayerNorm** | Rescales activations so a deep stack stays stable |
| **Tied LM head** | Reuses the embedding table to score all 50,257 next tokens |

| Stage | Size | Role |
|---|---:|---|
| Input ids | B × S | GPT-2 token ids |
| Token + position vectors | B × S × 512 | content plus order |
| Decoder block × 6 | B × S × 512 | causal attention, then MLP |
| Final LayerNorm | B × S × 512 | stabilize the last hidden state |
| Tied LM head | B × S × 50,257 | next-token logits |

![Parameter budget](docs/figures/param_budget.png)

The selected network has **44,646,912** trainable parameters. More than half sit in the tied embedding table. Without tying, the same architecture would cross the homework limit of 50 million parameters.

| Hyperparameter | Value |
|---|---:|
| Width `d_model` | 512 |
| Heads | 8 |
| Layers | 6 |
| Feed-forward width | 2048 |
| Dropout | 0.2 |
| Max sequence length | 256 |
| Weight tying | yes |

---

## 🚂 Training and evaluation

![Training flow](docs/figures/training_flow.png)

```mermaid
flowchart TD
    A["Shuffle a mini-batch of sentences"] --> B["Forward pass: next-token logits"]
    B --> C["Cross-entropy, ignore padding"]
    C --> D["AdamW update, clip gradients"]
    D --> E["End of epoch: validation perplexity"]
    E --> F{"Validation perplexity improved?"}
    F -->|yes| G["Save checkpoint"]
    F -->|no for 5 epochs| H["Stop and restore best weights"]
    G --> A

    style A fill:#1f3a5f,color:#fff
    style C fill:#c45c26,color:#fff
    style D fill:#6c5ce7,color:#fff
    style G fill:#2a9d8f,color:#fff
    style H fill:#e17055,color:#fff
```

### Why cross-entropy, and why padding is ignored

Next-token prediction is multi-class classification at every position: one correct token out of 50,257. Cross-entropy is the matching loss. Padding is not a real target, so those positions are set to `-100` and dropped.

### Why AdamW, warmup, and cosine decay

- **AdamW** is the usual optimizer for Transformers. Weight decay `0.1` is applied to matrices only.
- **Warmup** for the first 5% of steps keeps a randomly initialized stack from taking a huge first update.
- **Cosine decay** lets later epochs make smaller refinements.
- Gradients are clipped to norm **1.0**.

### Why early stopping watches validation perplexity

Training loss can keep falling after the model has started to memorize the training sentences. Validation perplexity is the warning light. The test split is not used to choose the checkpoint.

### The interrupted run

The first five epochs used batch size 64 and reached validation perplexity **77.95**. Epoch 6 then ran out of memory on a shared GPU. Training resumed from that checkpoint with batch size **32** and learning rate **2e-4**. The best validation perplexity, **61.95**, arrived later in the resumed run.

---

## 📈 Learning curves

![First five epochs](docs/figures/early_curves.png)

In epoch 1, training perplexity falls from chance-level thousands to **968**, and validation perplexity falls to **255**. By epoch 5 validation perplexity is **77.95**.

![Combined learning curves](docs/figures/learning_curves.png)

After the best checkpoint, training perplexity keeps falling while validation perplexity flattens and then jitters between about **62** and **66**. That gap is overfitting. Early stopping refuses the later weights even though they fit the training set more tightly.

---

## 🏆 Results

![Final perplexity by split](docs/figures/ppl_bars.png)

| Split | Perplexity | Total loss |
|---|---:|---:|
| Train | 43.93 | 4,602,745.80 |
| Validation | 61.95 | 396,954.76 |
| **Test** | **53.73** | **434,265.87** |

These numbers come from the provided `perplexity()` function. Train perplexity is lowest, as expected. Validation perplexity is the number used to choose the checkpoint. Test perplexity is the generalization estimate.

CPU evaluation of the test set with `evaluation.py` takes about **56 seconds**, inside the 20-minute autograder timeout.

---

## 🎲 Sampling: greedy, top-k, and top-p

Perplexity measures how well the model **scores real text**. Generation asks a harder question: if the model writes its own continuation, does it sound like English?

| Method | Rule used here | What happened |
|---|---|---|
| Greedy | always take the top token | often loops, especially on `<unk>` |
| Top-k | sample from the 40 most likely tokens, temperature 0.8 | more varied, still uneven |
| Top-p | sample from the smallest set with cumulative probability 0.9 | least repetitive of the three |

![Decoding behaviour on three prompts](docs/figures/sampling_compare.png)

On the three recorded prompts:

| Method | `<unk>` share | Unique-token ratio |
|---|---:|---:|
| Greedy | 0.397 | 0.293 |
| Top-k | 0.208 | 0.547 |
| Top-p | 0.104 | 0.657 |

**Prompt:** `the company said`

```text
greedy: the company said the company has been <unk> by the company 's <unk> unit
top-k:  the company said its $ N million loss were sold at $ N million
top-p:  the company said it is still a return to sell its N N stake in the u.s. ...
```

None of the three methods gives fully natural paragraphs. Greedy decoding is the weakest. Top-p is the most varied, and it sometimes picks up the Journal style of the corpus, but the sentences are still only partly grammatical. That is expected: 44 million parameters and about one million training tokens can learn local news phrasing more easily than long-range storytelling.

To regenerate samples:

```bash
cd hw2
python generate.py --prompt "the company said"
```

---

## 🔎 What we infer, and how to make it better

The headline score answers one question: how well the model assigns probability to held-out Penn Treebank tokens. The samples answer a second question: whether those probabilities are enough to write.

### What the scores imply

- Validation perplexity fell from **255** after epoch 1 to **61.95** at the selected checkpoint.
- Train / val / test perplexity is **43.93 / 61.95 / 53.73**. The remaining gap is generalization, not a failure to optimize.
- Further gains on this small corpus are more likely to come from **regularization** than from adding more layers.

### What the samples imply

Local next-token guesses can be sensible even when a long continuation is not. After `the company said`, the top choices are plausible. Once greedy decoding emits `<unk>`, the most likely continuation can be another `<unk>`, and the loop continues. Sampling breaks those loops.

### Limits of the current design

- The corpus is small, about 1.2 million GPT-2 training tokens.
- Penn Treebank text is already damaged by `<unk>` and `N` replacements.
- Sinusoidal positions are fixed; they are not learned from this corpus.
- Training used one architecture, not a full hyper-parameter search.
- Pad and EOS share an id, so a missing attention mask would silently corrupt training.

### How the system can be made better

| Change | What it targets | Risk |
|---|---|---|
| Higher dropout or weight decay | late overfitting | may raise train perplexity |
| Smaller width or fewer layers | memorization on 1M tokens | may underfit |
| RoPE instead of sinusoidal positions | relative order | must retrain |
| Block `<unk>` loops at decoding time | greedy collapse | changes the sample distribution |
| A corpus-specific BPE tokenizer | fewer broken names | perplexity is not comparable across tokenizers |

**Keep these choices.** The task should stay next-token prediction with a causal mask. Padding must stay excluded from the loss. The checkpoint should still be chosen by validation perplexity, and the test split should stay unused until that choice is frozen.

---

## 🚀 Quick start

```bash
cd hw2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train the selected architecture
python main.py

# Score best_model.pt on the provided test split
python evaluation.py --model_path best_model.pt

# Evaluate an already trained checkpoint on all three splits
python main.py --eval_only --model_path best_model.pt

# Generate continuations
python generate.py --prompt "the company said"
```

Useful defaults in `main.py`:

| Flag | Default |
|---|---|
| `--batch_size` | `32` |
| `--epochs` | `30` |
| `--lr` | `3e-4` |
| `--seed` | `243` |
| `--eval_only` | off |
| `--resume` | off |

`evaluation.py` rebuilds the architecture through `get_best_model_definition()`, so the saved checkpoint and `BEST_CONFIG` in `model.py` must stay matched.

The trained weights are **171 MB**, so they are not meant to go into the Gradescope zip. Upload `best_model.pt` to Google Drive, put the file id in `download_best_model.py`, then build the submission zip.

---

## 🗂️ Repository map

```text
homework2/
├── README.md                         ← you are here
├── docs/figures/                     ← plots used in this README
├── Hw2 .pdf                          ← homework instructions
└── hw2/
    ├── model.py                      ← CausalPress, get_best_model_definition()
    ├── train.py                      ← next-token training and early stopping
    ├── main.py                       ← train, then score all three splits
    ├── data.py                       ← GPT-2 tokenizer and DataLoaders
    ├── evaluation.py                 ← provided perplexity() function
    ├── generate.py                   ← greedy, top-k, and top-p sampling
    ├── download_best_model.py        ← fetch best_model.pt from Google Drive
    ├── best_model.pt                 ← selected checkpoint
    ├── results.json                  ← perplexity, loss, and training history
    ├── hw2_report.pdf                ← short homework submission writeup
    ├── hw2_technical_report.pdf      ← long-form technical writeup
    ├── technical_report_figures/     ← figures used in the technical report
    ├── data/                         ← train / val / test sentences
    └── requirements.txt
```

---

## ✅ Design choices at a glance

| Decision | Choice | Why |
|---|---|---|
| Tokenizer | GPT-2 BPE | provided pipeline; open vocabulary |
| Positions | Sinusoidal | provided module; no extra parameters |
| Attention | 8-head causal | homework allows multi-head; the mask stops cheating |
| Block layout | Pre-norm + residual | GPT-style and stable |
| Output | Tied LM head | stay under 50M parameters |
| Loss | Cross-entropy, ignore pad | matches next-token prediction |
| Optimizer | AdamW + warmup / cosine | standard Transformer recipe |
| Stopping | Patience 5 on val perplexity | stops after memorization starts |
| Model pick | Best validation perplexity | test data reserved for the final estimate |

---

<div align="center">

**CausalPress** · decoder-only language modelling on Penn Treebank  
Test perplexity **53.73** · 44.6M parameters · GPT-2 tokenizer

</div>
