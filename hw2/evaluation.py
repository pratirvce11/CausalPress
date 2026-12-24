"""
Official perplexity evaluation for the trained language model.

perplexity(model, dataloader) is the function the autograder and the
homework report both rely on. It must stay compatible with any model
whose forward(input_ids, attention_mask) returns logits of shape
(batch, sequence, vocab_size).

Next-token scoring:
    If a padded sequence is [EOS, t1, t2, t3, EOS, PAD, PAD], then
        inputs  = [EOS, t1, t2, t3, EOS, PAD]
        targets = [t1,  t2, t3, EOS, PAD, PAD]
    Padding targets are replaced with -100 so CrossEntropyLoss ignores
    them. Only real next tokens contribute to the loss.

Perplexity is exp(average negative log-likelihood) over those real
target tokens. Lower is better. A uniform guess over the 50,257-token
GPT-2 vocabulary would score about 50,257.
"""

import torch
from util import get_model_device
from data import GPTTokenizedData
from model import get_best_model_definition
from torch import nn
import math
import argparse


def perplexity(model, dataloader):
    """Compute perplexity and total NLL on one DataLoader.

    Args:
        model: a language model already on CPU or GPU. Must accept
            (input_ids, attention_mask) and return (B, S, V) logits.
        dataloader: yields dicts with "input_ids" and "attention_mask".
    Returns:
        (perplexity, total_loss) where total_loss is the summed negative
        log-likelihood over every non-padding target token.
    """
    model.eval()
    device = get_model_device(model)

    # reduction='sum' adds the NLL of every scored token. Dividing by the
    # token count later gives the average loss that perplexity needs.
    # ignore_index=-100 skips positions we mark as padding.
    loss_fn = nn.CrossEntropyLoss(reduction='sum', ignore_index=-100)

    total_loss = 0.
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)

            # One-token shift: the model sees tokens [0 .. S-2] and must
            # predict tokens [1 .. S-1]. The first token is never a target.
            targets = input_ids[:, 1:]
            inputs = input_ids[:, :-1]

            padding_mask = batch['attention_mask'].to(device)
            # Masks must be shifted the same way as inputs and targets,
            # otherwise a real token could be scored against a pad, or a
            # pad could be treated as a real target.
            target_padding_mask = padding_mask[:, 1:]
            input_padding_mask = padding_mask[:, :-1]

            # replace targets with -100 where it's padding
            # CrossEntropyLoss then drops those positions from the sum.
            targets = targets.masked_fill(target_padding_mask==0, -100).view(-1)

            # logits: (B, S-1, vocab). Flatten to (B*(S-1), vocab) so the
            # loss can compare every position against its target id.
            logits = model(inputs, input_padding_mask)
            B, S, V = logits.shape
            logits = logits.view(-1, V)

            total_loss += loss_fn(logits, targets).item()

            # Count only real (non-pad) target tokens. This is the
            # denominator of the average NLL.
            total_tokens += target_padding_mask.sum().item()

    # perplexity = exp(average NLL). Using the natural exponential matches
    # CrossEntropyLoss, which uses natural log.
    perplexity = math.exp(total_loss / total_tokens)

    return perplexity, total_loss


def parse_arguments():
    """
    Parse command line arguments for model evaluation.

    Returns:
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description="Evaluate a trained transformer model")
    parser.add_argument('--model_path', default='./best_model.pt', help='Path to the trained model file')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for evaluation')

    return parser.parse_args()


def main():
    """Load the submitted checkpoint and print test-set perplexity.

    The autograder runs this file on a CPU-only machine with a 20-minute
    timeout, so the model is rebuilt from get_best_model_definition()
    and scored only on the test split.
    """
    args = parse_arguments()

    tokenized = GPTTokenizedData(args.batch_size)
    dataloaders = tokenized.dataloaders

    vocab_size = tokenized.vocab_size
    # Architecture must match the saved state_dict exactly, including
    # d_model, n_heads, n_layers, and weight tying.
    model = get_best_model_definition(vocab_size)
    model.load_state_dict(torch.load(args.model_path, map_location='cpu', weights_only=False))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    ppl, loss = perplexity(model, dataloaders['test'])

    print(f"Perplexity: {ppl}, Total loss: {loss}")


if __name__ == "__main__":
    main()
