"""
Training loop for next-token language modelling.

For a token sequence [t0, t1, ..., tS] the model sees [t0, ..., tS-1] and must
predict [t1, ..., tS]. Padding targets are replaced with -100 so
CrossEntropyLoss ignores them.

After every epoch the validation perplexity is measured. The checkpoint with
the lowest validation perplexity is kept, and training stops early if that
metric does not improve for `patience` epochs.

Optimizer recipe:
    AdamW, betas (0.9, 0.95)
    weight decay 0.1 on matrices only (not on biases or LayerNorm scales)
    linear warmup for the first 5% of steps, then cosine decay to min_lr
    gradient clipping at global norm 1.0
"""

import math
import time

import torch
from torch import nn
from torch.optim import AdamW

from evaluation import perplexity


def _shift_batch(batch, device):
    """Build next-token inputs/targets and a padding mask from a collated batch.

    Example for one row [EOS, t1, t2, EOS, PAD]:
        inputs              = [EOS, t1, t2, EOS]
        targets             = [t1,  t2, EOS, -100]
        input_padding_mask  = [1,   1,  1,  1]
        (the last target is padding, so it becomes -100)

    The model never sees the last token of the original sequence as an
    input, because that token is only a target. This is the same shift
    that evaluation.perplexity() uses, so the training objective matches
    the reported metric.
    """
    input_ids = batch["input_ids"].to(device)
    padding_mask = batch["attention_mask"].to(device)

    inputs = input_ids[:, :-1]
    targets = input_ids[:, 1:]
    input_padding_mask = padding_mask[:, :-1]
    target_padding_mask = padding_mask[:, 1:]

    # CrossEntropyLoss ignores positions whose target is -100.
    targets = targets.masked_fill(target_padding_mask == 0, -100)
    return inputs, targets, input_padding_mask


def _lr_at_step(step, warmup_steps, total_steps, base_lr, min_lr):
    """Linear warmup followed by cosine decay down to min_lr.

    Warmup: a randomly initialized Transformer can take a huge first step
    if the full learning rate is applied immediately. The rate therefore
    rises linearly from ~0 to base_lr over warmup_steps.

    Cosine decay: after warmup, the rate follows half a cosine from
    base_lr down to min_lr, so later epochs make smaller refinements.
    """
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def _set_lr(optimizer, lr):
    """Overwrite the learning rate of every AdamW parameter group."""
    for group in optimizer.param_groups:
        group["lr"] = lr


def train_model(
    model,
    dataloader,
    save_path="best_model.pt",
    val_dataloader=None,
    epochs=30,
    learning_rate=3e-4,
    min_lr=3e-5,
    weight_decay=0.1,
    warmup_ratio=0.05,
    grad_clip=1.0,
    patience=5,
    log_every=100,
):
    """Train `model` with AdamW and keep the best validation checkpoint.

    Args:
        model: GPTLanguageModel already moved to the training device.
        dataloader: training DataLoader yielding GPT-2 batches.
        save_path: where to write the best state_dict.
        val_dataloader: if given, used for early stopping / checkpointing.
        epochs: maximum number of passes over the training set.
        learning_rate: peak AdamW learning rate after warmup.
        min_lr: floor of the cosine schedule.
        weight_decay: AdamW decay applied to matrices only.
        warmup_ratio: fraction of total steps spent in linear warmup.
        grad_clip: max global gradient norm.
        patience: stop if val perplexity fails to improve for this many epochs.
        log_every: print a running train loss every this many mini-batches.
    Returns:
        history: list of per-epoch dicts (losses, perplexities, seconds).
    """
    device = next(model.parameters()).device
    # Mean reduction: the backward pass sees average NLL over non-pad tokens.
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    # Biases and LayerNorm scales are not weight-decayed, following GPT-2 / AdamW practice.
    # A 1-D parameter is a bias or a LayerNorm scale/bias; decaying those
    # tends to hurt Transformer training.
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    optimizer = AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )

    steps_per_epoch = len(dataloader)
    total_steps = max(epochs * steps_per_epoch, 1)
    warmup_steps = max(int(total_steps * warmup_ratio), 1)

    best_val = float("inf")
    epochs_without_improve = 0
    global_step = 0
    history = []

    # If we resume from a checkpoint, seed early stopping with the current val score.
    # Also write that checkpoint immediately so save_path always holds a
    # loadable state_dict, even if the first new epoch is worse.
    if val_dataloader is not None:
        current_val, _ = perplexity(model, val_dataloader)
        best_val = current_val
        torch.save(model.state_dict(), save_path)
        print(f"starting val_ppl {current_val:.2f}", flush=True)
        model.train()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_tokens = 0
        start = time.time()

        for batch_idx, batch in enumerate(dataloader, start=1):
            inputs, targets, input_padding_mask = _shift_batch(batch, device)

            # Update the learning rate every step, not every epoch, so the
            # warmup and cosine curves are smooth.
            lr = _lr_at_step(global_step, warmup_steps, total_steps, learning_rate, min_lr)
            _set_lr(optimizer, lr)

            logits = model(inputs, input_padding_mask)
            # Flatten (B, S, V) -> (B*S, V) and (B, S) -> (B*S,) for the loss.
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Clip before the optimizer step so a single bad batch cannot
            # produce an exploding update.
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            # Weight the running average by the number of real tokens, so a
            # short padded batch does not count as much as a full one.
            n_tokens = (targets != -100).sum().item()
            running_loss += loss.item() * n_tokens
            running_tokens += n_tokens
            global_step += 1

            if log_every and batch_idx % log_every == 0:
                avg = running_loss / max(running_tokens, 1)
                print(
                    f"  epoch {epoch:02d}  step {batch_idx:04d}/{steps_per_epoch}  "
                    f"train_loss {avg:.4f}  train_ppl {math.exp(avg):.2f}  lr {lr:.2e}",
                    flush=True,
                )

        train_loss = running_loss / max(running_tokens, 1)
        train_ppl = math.exp(train_loss)
        elapsed = time.time() - start

        val_ppl = None
        val_loss = None
        if val_dataloader is not None:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            val_ppl, val_total_loss = perplexity(model, val_dataloader)
            # perplexity() returns total NLL; convert to a per-token loss for logging.
            n_val_tokens = 0
            for batch in val_dataloader:
                n_val_tokens += batch["attention_mask"][:, 1:].sum().item()
            val_loss = val_total_loss / max(n_val_tokens, 1)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_ppl": train_ppl,
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "seconds": elapsed,
        }
        history.append(record)

        msg = (
            f"epoch {epoch:02d}/{epochs}  train_loss {train_loss:.4f}  "
            f"train_ppl {train_ppl:.2f}  time {elapsed:.1f}s"
        )
        if val_ppl is not None:
            msg += f"  val_loss {val_loss:.4f}  val_ppl {val_ppl:.2f}"
        print(msg, flush=True)

        # Checkpoint on validation improvement. If there is no val loader,
        # every epoch is treated as an improvement and the latest weights
        # are saved.
        improved = val_ppl is None or val_ppl < best_val
        if improved:
            if val_ppl is not None:
                best_val = val_ppl
            torch.save(model.state_dict(), save_path)
            epochs_without_improve = 0
            print(f"  saved checkpoint to {save_path}", flush=True)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(
                    f"Early stopping: validation perplexity did not improve for {patience} epochs.",
                    flush=True,
                )
                break

    # Restore the best weights so the caller evaluates the checkpoint we saved.
    if val_dataloader is not None:
        state = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(state)

    return history
