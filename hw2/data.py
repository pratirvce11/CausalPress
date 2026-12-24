"""
Penn Treebank loading, GPT-2 tokenization, and padded DataLoaders.

Each text file has one sentence per line. This module turns those lines into
integer token ids that the language model can consume.

Pipeline for every sentence:
    raw line
      -> GPT-2 BPE ids (subword pieces, not whole words)
      -> wrap with EOS at both ends: [EOS, t1, t2, ..., tn, EOS]
      -> attention mask of 1s (padding is added later by the collator)

GPT-2 has no dedicated pad token, so EOS is reused as the pad id. A real
end-of-sentence EOS and a padding EOS therefore share the same integer.
The attention mask is the only signal that tells them apart: 1 = real token,
0 = padding. Training and evaluation must pass that mask through, otherwise
the model would treat pad tokens as ordinary context.

The provided perplexity() function expects each batch to be a dict with
keys "input_ids" and "attention_mask". Every DataLoader built here follows
that contract.
"""

from transformers import GPT2Tokenizer, DataCollatorWithPadding
from datasets import Dataset
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod


def get_data(split):
    """Read one split from ./data/{split}.txt.

    Args:
        split: "train", "val", or "test".
    Returns:
        A list of strings, one sentence (or line) per entry, including the
        trailing newline that readlines() keeps.
    """
    with open(f"./data/{split}.txt") as f:
        return f.readlines()


class TokenizedData(ABC):
    """Interface that any tokenizer / DataLoader pair must implement.

    The homework allows alternative tokenizations (character, word, custom
    BPE) as long as they expose the same three properties and return batches
    with "input_ids" and "attention_mask". evaluation.py depends on that.
    """

    @property
    @abstractmethod
    def vocab_size(self):
        """Number of distinct token ids. Used to size the embedding table."""
        raise NotImplementedError()

    @property
    @abstractmethod
    def padding_token(self):
        """Token id used to fill shorter sequences up to the batch width."""
        raise NotImplementedError()

    @property
    @abstractmethod
    def dataloaders(self):
        """Dict mapping split name -> PyTorch DataLoader."""
        raise NotImplementedError()


class GPTTokenizedData(TokenizedData):
    """GPT-2 BPE tokenizer plus train / val / test DataLoaders.

    Vocabulary size is 50,257. The longest wrapped training sentence is
    142 tokens, so max_length=150 during encoding is enough for this corpus.
    """

    def __init__(self, batch_size=64):
        # Tokenizer must exist before dataloaders, because encoding uses it.
        self._prepare_tokenizer()
        self.batch_size = batch_size
        self._prepare_dataloaders()

    def _prepare_tokenizer(self):
        """Load the pretrained GPT-2 BPE tokenizer and set a pad token.

        GPT-2 was trained without a pad token. Hugging Face still requires
        one for batched padding, so we reuse EOS (id 50256). The attention
        mask, not the token id, is what marks padding.
        """
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer

    @property
    def vocab_size(self):
        return self.tokenizer.vocab_size

    @property
    def padding_token(self):
        return self.tokenizer.pad_token

    @property
    def dataloaders(self):
        return self._dataloaders

    def _prepare_dataloaders(self):
        """Tokenize every split once, then wrap each split in a DataLoader.

        Tokenization is done up front so training does not re-encode the
        same sentences every epoch. The collator pads each mini-batch to
        the longest sequence in that batch (dynamic padding), which is
        cheaper than padding every sentence to a global maximum.
        """

        def tokenize_with_eos(samples, tokenizer):
            """Encode sentences and wrap each one with EOS at both ends.

            Why wrap with EOS?
                Language-model training needs a start-of-sequence marker so
                the first real token can be predicted from something, and an
                end-of-sequence marker so the model can learn to stop.
                GPT-2 uses the same EOS id for both roles.

            Example, after encoding a 3-token sentence [t1, t2, t3]:
                input_ids      = [EOS, t1, t2, t3, EOS]
                attention_mask = [1,   1,  1,  1,  1]

            Training later shifts this by one token:
                model input  = [EOS, t1, t2, t3]
                target       = [t1,  t2, t3, EOS]
            so position i is trained to predict token i+1.

            Args:
                samples: list of raw strings from get_data().
                tokenizer: GPT2Tokenizer with pad_token already set.
            Returns:
                dict with lists "input_ids" and "attention_mask".
            """
            result = {"input_ids": [], "attention_mask": []}

            for sent in samples:
                # Truncate only as a safety net. On this corpus the longest
                # sample is 143 tokens after BPE, so max_length=150 never
                # actually cuts a sentence.
                tokens = tokenizer.encode(sent, truncation=True, max_length=150)

                # Prepend and append EOS. encode() does not add them itself.
                tokens_with_eos = [tokenizer.eos_token_id] + tokens + [tokenizer.eos_token_id]

                result["input_ids"].append(tokens_with_eos)
                # Every token in this unpadded sequence is real, so the mask
                # is all ones. The collator will append zeros for padding.
                result["attention_mask"].append([1] * len(tokens_with_eos))

            return result

        self._dataloaders = {}
        for split in ["train", "test", "val"]:
            data = get_data(split)

            encoded_input = tokenize_with_eos(data, self.tokenizer)
            # Hugging Face Dataset is a convenient in-memory table of lists.
            tokenized_dataset = Dataset.from_dict(encoded_input)
            # Pads input_ids with pad_token_id and attention_mask with 0,
            # up to the longest sequence in the current mini-batch.
            data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)

            # Shuffle only the training split so SGD sees a different order
            # each epoch. Validation and test stay deterministic for evaluation.
            self._dataloaders[split] = DataLoader(
                tokenized_dataset,
                batch_size=self.batch_size,
                shuffle=(split == "train"),
                collate_fn=data_collator,
            )
