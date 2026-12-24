"""
Entry point: train the decoder-only language model and report perplexity.

Typical usage (from the hw2/ directory):
    python main.py
    python main.py --eval_only --model_path best_model.pt
    python main.py --resume --model_path best_model.pt --batch_size 32 --lr 2e-4

What this script does, in order:
    1. Parse CLI flags and seed RNGs.
    2. Build GPT-2 DataLoaders and the submitted architecture.
    3. Abort if the model exceeds the 50 million parameter cap.
    4. Optionally load a checkpoint (--eval_only or --resume).
    5. Train, unless --eval_only was set.
    6. Score train / val / test with the provided perplexity() function.
    7. Write config, history, and scores to results.json.
"""

import argparse
import json
import random

import numpy as np
import torch

from data import GPTTokenizedData
from evaluation import perplexity
from model import BEST_CONFIG, get_best_model_definition
from train import train_model
from util import count_trainable_parameters


def set_seed(seed):
    """Seed Python, NumPy and PyTorch for more comparable reruns.

    Full determinism on GPU is not guaranteed (some CUDA kernels are
    nondeterministic), but a fixed seed still makes two runs start from
    the same initialization and the same first shuffle.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    """CLI flags. Defaults match the selected training recipe."""
    parser = argparse.ArgumentParser(description="Train and evaluate a GPT-style language model")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=243)
    parser.add_argument("--model_path", default="best_model.pt")
    # Skip training and only score an existing checkpoint.
    parser.add_argument("--eval_only", action="store_true")
    # Load weights, then keep training (used after the GPU OOM interrupt).
    parser.add_argument("--resume", action="store_true", help="Continue training from --model_path")
    parser.add_argument("--results_path", default="results.json")
    return parser.parse_args()


def evaluate_all_splits(model, dataloaders):
    """Return perplexity and total NLL for train, validation and test.

    The homework asks for both numbers that perplexity() returns.
    Perplexity is the headline metric; total loss is the summed NLL
    over every non-padding target token in that split.
    """
    results = {}
    for split in ["train", "val", "test"]:
        ppl, total_loss = perplexity(model, dataloaders[split])
        results[split] = {"perplexity": ppl, "total_loss": total_loss}
        print(f"{split:5s}  perplexity {ppl:.4f}  total_loss {total_loss:.4f}", flush=True)
    return results


def main():
    args = parse_args()
    set_seed(args.seed)

    # Tokenize once. The same loaders are reused for training and scoring.
    tokenized = GPTTokenizedData(batch_size=args.batch_size)
    dataloaders = tokenized.dataloaders
    vocab_size = tokenized.vocab_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Rebuild the exact architecture that get_best_model_definition()
    # will also rebuild at evaluation time.
    model = get_best_model_definition(vocab_size)
    n_params = count_trainable_parameters(model)
    print(f"device={device}  vocab_size={vocab_size}  trainable_parameters={n_params:,}")
    print(f"config={BEST_CONFIG}")
    if n_params > 50_000_000:
        raise RuntimeError(f"Model has {n_params:,} parameters, which exceeds the 50M limit.")

    model.to(device)

    history = []
    # Both --eval_only and --resume need the saved weights. Training from
    # scratch leaves the randomly initialized model as-is.
    if args.eval_only or args.resume:
        state = torch.load(args.model_path, map_location=device, weights_only=False)
        model.load_state_dict(state)
    if not args.eval_only:
        history = train_model(
            model,
            dataloaders["train"],
            save_path=args.model_path,
            val_dataloader=dataloaders["val"],
            epochs=args.epochs,
            learning_rate=args.lr,
        )

    print("\nFinal evaluation")
    split_results = evaluate_all_splits(model, dataloaders)

    # Persist everything the report and README quote, so the numbers can
    # be checked without re-running evaluation.
    payload = {
        "config": BEST_CONFIG,
        "trainable_parameters": n_params,
        "history": history,
        "results": split_results,
    }
    with open(args.results_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.results_path}")


if __name__ == "__main__":
    main()
