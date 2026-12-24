"""
Generate text from the trained language model with several decoding methods.

This script supports the optional sampling extra-credit task:
    python generate.py --prompt "the company said"

Three decoding rules are compared:
    greedy  - always take the single most likely next token
    top-k   - keep the k most likely tokens, then sample
    top-p   - keep the smallest nucleus whose mass exceeds p, then sample

The prompt is wrapped with a leading EOS so the prefix matches the format
the model saw during training. Generation stops early if EOS is sampled.
"""

import argparse

import torch

from data import GPTTokenizedData
from model import get_best_model_definition


# Default prompts in the Wall Street Journal style of Penn Treebank.
DEFAULT_PROMPTS = [
    "the company said",
    "in the past year",
    "analysts expect",
]


def decode_methods():
    """Return (display name, generate() kwargs) for each decoding rule.

    temperature=0.0 forces greedy argmax inside model.generate().
    The stochastic methods use temperature 0.8, which slightly sharpens
    the distribution without collapsing it to greedy.
    """
    return [
        ("greedy", dict(temperature=0.0)),
        ("top-k (k=40)", dict(temperature=0.8, top_k=40)),
        ("top-p (p=0.9)", dict(temperature=0.8, top_p=0.9)),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="best_model.pt")
    # Repeat --prompt to generate from several prefixes in one run.
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--max_new_tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=243)
    args = parser.parse_args()

    # Seed so top-k / top-p samples are reproducible across reruns.
    torch.manual_seed(args.seed)
    tokenized = GPTTokenizedData(batch_size=1)
    tokenizer = tokenized.tokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Same architecture rebuild as evaluation.py, then load the checkpoint.
    model = get_best_model_definition(tokenized.vocab_size)
    state = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS
    for prompt in prompts:
        print("=" * 72)
        print(f"PROMPT: {prompt}")
        # Match training format: sequences start with EOS.
        # tokenizer.encode() does not add special tokens by default.
        prefix = [tokenizer.eos_token_id] + tokenizer.encode(prompt)
        input_ids = torch.tensor([prefix], device=device)
        for name, kwargs in decode_methods():
            output = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                **kwargs,
            )
            # skip_special_tokens drops the leading EOS from the printed text.
            text = tokenizer.decode(output[0].tolist(), skip_special_tokens=True)
            print(f"\n[{name}]\n{text}")
        print()


if __name__ == "__main__":
    main()
