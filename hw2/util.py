"""Small helpers shared by training and evaluation."""


def count_trainable_parameters(model):
    """Return the number of parameters that receive gradients.

    The homework caps the model at 50 million trainable parameters.
    Frozen buffers (sinusoidal positions, causal mask) are excluded
    because requires_grad is False for them.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_device(model):
    """Return the device of the model's first parameter.

    evaluation.perplexity() uses this so batches are moved to the same
    device as the model, whether that is CPU or CUDA.
    """
    return next(model.parameters()).device
