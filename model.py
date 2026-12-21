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
    n = len(y_onehot)
    # Softmax followed by cross-entropy has the simple gradient: predicted minus true.
    dz2 = (cache["probs"] - y_onehot) / n
    dW2 = cache["a1"].T @ dz2
    db2 = dz2.sum(axis=0)

    da1 = dz2 @ params["W2"].T
    # ReLU passes the gradient only where its input was positive.
    dz1 = da1 * (cache["z1"] > 0)
    dW1 = cache["x"].T @ dz1
    db1 = dz1.sum(axis=0)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
