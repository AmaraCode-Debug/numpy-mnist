import numpy as np


def init_params(n_in=784, n_hidden=64, n_out=10, seed=0):
    rng = np.random.default_rng(seed)
    # He initialization keeps the variance of ReLU activations stable across layers.
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


def relu(z):
    return np.maximum(0, z)


def softmax(logits):
    # Subtracting the row max does not change the result but stops exp() from overflowing.
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def forward(params, x_batch):
    z1 = x_batch @ params["W1"] + params["b1"]
    a1 = relu(z1)
    logits = a1 @ params["W2"] + params["b2"]
    probs = softmax(logits)
    cache = {"x": x_batch, "z1": z1, "a1": a1, "probs": probs}
    return probs, cache


def cross_entropy(probs, y_onehot):
    # Clip so log(0) never happens when the model is confidently wrong.
    clipped = np.clip(probs, 1e-12, 1.0)
    return -np.sum(y_onehot * np.log(clipped)) / len(y_onehot)


def backward(params, cache, y_onehot):
    # TODO(me): return a dict with the same keys as params ("W1", "b1", "W2", "b2"),
    # each holding the gradient of the mean cross-entropy loss with respect to that parameter.
    # Work from the output back to the input using cache["x"], cache["z1"], cache["a1"], cache["probs"].
    # Remember the loss is averaged over the batch, so divide by the batch size once.
    # Each gradient must have the same shape as the parameter it belongs to.
    raise NotImplementedError("backward() is mine to write")
