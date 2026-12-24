"""
Decoder-only Transformer language model (GPT-style).

The model maps a sequence of token ids to a distribution over the next token
at every position:

    token ids -> token embeddings + sinusoidal positions
             -> N pre-norm decoder blocks (masked self-attention + MLP)
             -> final LayerNorm
             -> linear projection onto the vocabulary

Self-attention is causal: position t may only attend to positions <= t.
Padding keys are also masked so padded tokens cannot influence real tokens.

evaluation.py calls:
    logits = model(inputs, input_padding_mask)
and expects logits of shape (batch, sequence, vocab_size).

The submitted checkpoint uses BEST_CONFIG at the bottom of this file.
get_best_model_definition() must rebuild that exact architecture so the
saved state_dict can load during autograder evaluation.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalPositions(nn.Module):
    """Fixed sine/cosine position encodings from "Attention Is All You Need".

    Attention by itself is permutation-invariant: without a position signal,
    "dog bites man" and "man bites dog" would look the same. These encodings
    add a unique vector to each position. They are registered as a buffer,
    so they move with the model but are not trained and do not count toward
    the 50 million parameter cap.

    For position pos and dimension i:
        PE(pos, 2i)   = sin(pos / 10000^{2i/d})
        PE(pos, 2i+1) = cos(pos / 10000^{2i/d})
    The homework-provided implementation computes the frequency with
    exp(-2i/d * log(10000)) for numerical stability.
    """

    def __init__(self, max_seq_len, d_model):
        super().__init__()

        position = torch.arange(max_seq_len).unsqueeze(-1)  # S, 1
        # inside sine / cosine we have pos * (10_000**-2m/d)
        # for stability, calculate instead exp(-2m/d * log(10_000))
        # multiplier shape D/2, then S, 1 * D/2 -> S, D/2
        multiplier = torch.exp((torch.arange(0, d_model, 2) / d_model) * -math.log(10_000))

        pe = torch.zeros(max_seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * multiplier)  # S, D/2
        pe[:, 1::2] = torch.cos(position * multiplier)

        # Buffer, not a Parameter: saved in the state_dict, never updated.
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x has shape B, S, D
        # Slice the table to the current sequence length so a short batch
        # does not need the full max_seq_len table.
        batch_seq_len = x.shape[1]
        return x + self.pe[:batch_seq_len, :]


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask and optional padding mask.

    For each head the attention weights are
        softmax(Q K^T / sqrt(d_head))
    after illegal positions (future tokens and padding keys) are set to -inf.

    Multi-head: d_model is split into n_heads subspaces of size
    d_head = d_model / n_heads. Each head attends independently, then the
    head outputs are concatenated and mixed by out_proj. With the submitted
    config that is 8 heads of size 64.

    Why the scale 1/sqrt(d_head)? Dot products of d_head-dimensional vectors
    grow with d_head. Without the scale, softmax would saturate and gradients
    would vanish.
    """

    def __init__(self, d_model, n_heads, dropout, max_seq_len):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        # One fused projection produces Q, K and V, then they are split.
        # This is equivalent to three separate Linear layers and is the
        # usual GPT implementation.
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # True above the diagonal: those keys are in the future and must be masked.
        # Built once up to max_seq_len and sliced to the current length in forward.
        # persistent=False: the mask is a constant, so it need not live in the
        # checkpoint. evaluation.py rebuilds the module, which recreates it.
        causal = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(self, x, padding_mask=None):
        """
        Args:
            x: (B, S, D) hidden states after LayerNorm.
            padding_mask: optional (B, S) with 1 for real tokens, 0 for pad.
        Returns:
            (B, S, D) attention output, ready to be added as a residual.
        """
        batch_size, seq_len, d_model = x.shape

        qkv = self.qkv(x)  # B, S, 3D
        query, key, value = qkv.chunk(3, dim=-1)

        # B, S, D -> B, H, S, Dh so each head attends independently.
        def split_heads(tensor):
            return tensor.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        query, key, value = split_heads(query), split_heads(key), split_heads(value)

        # Attention scores: B, H, S, S
        # scores[b, h, i, j] = how much query i looks at key j.
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale

        # Causal mask: token t cannot look at tokens t+1, t+2, ...
        # Without this, position t could read the token it is supposed to
        # predict, and training perplexity would be meaningless.
        scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float("-inf"))

        if padding_mask is not None:
            # padding_mask is 1 for real tokens and 0 for pad tokens.
            # Mask pad keys so no query can attend to padding.
            # Broadcast over heads and query positions: B, 1, 1, S.
            pad_keys = padding_mask[:, None, None, :] == 0  # B, 1, 1, S
            scores = scores.masked_fill(pad_keys, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        # A fully-masked row (possible only for pathological empty inputs)
        # would produce NaNs; replace them with zeros for safety.
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_dropout(attn)

        context = torch.matmul(attn, value)  # B, H, S, Dh
        # Merge heads back: B, H, S, Dh -> B, S, D
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.resid_dropout(self.out_proj(context))


class FeedForward(nn.Module):
    """Position-wise MLP: Linear -> GELU -> Linear, with dropout.

    Applied independently at every sequence position. Attention mixes
    information across positions; this MLP rewrites the features inside
    one position. The hidden width d_ff is 4 * d_model in the submitted
    config (512 -> 2048 -> 512), which is the standard Transformer ratio.
    GELU is the GPT-2 nonlinearity.
    """

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm decoder block: residual attention, then residual MLP.

    Pre-norm (LayerNorm before each sublayer) is the GPT-2 layout and is more
    stable to train than the original post-norm Transformer.

        x = x + Attention(LayerNorm(x))
        x = x + MLP(LayerNorm(x))

    Residual connections give gradients a short path through a deep stack.
    The block does not change the tensor shape: (B, S, D) in, (B, S, D) out.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout, max_seq_len):
        super().__init__()
        self.ln_attn = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, max_seq_len)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, padding_mask=None):
        x = x + self.attn(self.ln_attn(x), padding_mask)
        x = x + self.ff(self.ln_ff(x))
        return x


class GPTLanguageModel(nn.Module):
    """Decoder-only language model trained with next-token prediction.

    There is no encoder and no cross-attention. Every layer rewrites the
    same sequence of vectors. The output at position t is a logit vector
    over the vocabulary for the token that should follow position t.
    """

    def __init__(
        self,
        vocab_size,
        d_model=512,
        n_heads=8,
        n_layers=6,
        d_ff=2048,
        dropout=0.2,
        max_seq_len=256,
        tie_weights=True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout_p = dropout
        self.max_seq_len = max_seq_len
        self.tie_weights = tie_weights

        # Lookup table: token id -> d_model vector. Shape (vocab_size, d_model).
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = SinusoidalPositions(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, d_ff, dropout, max_seq_len)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        # bias=False because a tied embedding table has no bias term.
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            # Share the input embedding matrix with the output projection.
            # This saves ~25M parameters on the GPT-2 vocabulary and usually
            # improves language-model perplexity. Without tying, this
            # architecture would exceed the 50 million parameter cap.
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        # Scale residual projections so deep stacks start with smaller updates.
        # GPT-2 uses std = 0.02 / sqrt(2 * n_layers) on the two projections
        # that write back into the residual stream (attention out_proj and
        # the second MLP linear).
        residual_std = 0.02 / math.sqrt(2 * n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ff.net[2].weight, mean=0.0, std=residual_std)

    def _init_weights(self, module):
        """GPT-2 style init: N(0, 0.02) for Linear and Embedding weights."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, attention_mask=None):
        """Return next-token logits for every position.

        Args:
            input_ids: LongTensor of shape (B, S).
            attention_mask: optional 0/1 tensor of shape (B, S). 0 marks padding.
        Returns:
            logits of shape (B, S, vocab_size). Softmax is applied later by
            the loss or by generate(), not here.
        """
        if input_ids.size(1) > self.max_seq_len:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds max_seq_len={self.max_seq_len}"
            )

        x = self.token_emb(input_ids)
        x = self.pos_emb(x)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x, attention_mask)

        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=40,
        temperature=1.0,
        top_k=None,
        top_p=None,
        eos_token_id=None,
    ):
        """Autoregressively extend a prompt.

        At each step the model reads the tokens generated so far, takes the
        logits of the last position, and chooses one next token. That token
        is appended and the process repeats.

        Sampling modes:
            greedy: temperature -> 0 or top_k=1
            top-k: keep the k most likely tokens, then sample
            top-p (nucleus): keep the smallest set of tokens whose
                cumulative probability exceeds p, then sample

        temperature < 1 sharpens the distribution; temperature > 1 flattens it.
        If the running sequence exceeds max_seq_len, only the last
        max_seq_len tokens are fed back in (a sliding window).
        """
        self.eval()
        generated = input_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.max_seq_len :]
            # Only the last position's logits are needed: that is the
            # distribution over the token we are about to append.
            logits = self.forward(context)[:, -1, :]

            if temperature <= 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    cutoff = values[:, -1].unsqueeze(-1)
                    # Everything below the k-th logit is removed.
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                if top_p is not None:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cumulative = torch.cumsum(probs, dim=-1)
                    # Remove tokens after the nucleus, but keep the first token
                    # that crosses the threshold.
                    remove = cumulative > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    # Scatter back to the original vocabulary order.
                    logits = torch.full_like(logits, float("-inf")).scatter(
                        1, sorted_idx, sorted_logits
                    )
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_id], dim=1)
            if eos_token_id is not None and torch.all(next_id.squeeze(-1) == eos_token_id):
                break
        return generated


# Hyperparameters of the submitted checkpoint. get_best_model_definition()
# must rebuild this exact architecture so the saved state_dict can load.
BEST_CONFIG = dict(
    d_model=512,       # hidden width; 8 heads of size 64
    n_heads=8,
    n_layers=6,        # depth chosen to stay under 50M parameters
    d_ff=2048,         # 4 * d_model
    dropout=0.2,       # Penn Treebank is small; dropout limits memorization
    max_seq_len=256,   # longest wrapped sentence is 142
    tie_weights=True,  # required to stay under the parameter cap
)


def get_best_model_definition(vocab_size):
    """
    This is the model that will be used in the evaluation script
    Ensure it matches the .pt file provided there
    """
    return GPTLanguageModel(vocab_size=vocab_size, **BEST_CONFIG)
