import numpy as np

from data import one_hot
from model import backward, cross_entropy, forward, init_params


def tiny_batch(seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5, 4))
    y = one_hot(rng.integers(0, 3, size=5), num_classes=3)
    return x, y


def test_forward_shapes_and_probabilities():
    params = init_params(n_in=784, n_hidden=64, n_out=10)
    x = np.random.default_rng(0).random((8, 784))
    probs, _ = forward(params, x)
    assert probs.shape == (8, 10)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_softmax_survives_large_logits():
    params = init_params(n_in=4, n_hidden=6, n_out=3)
    params["W2"] *= 1e4
    x, _ = tiny_batch()
    probs, _ = forward(params, x)
    assert np.all(np.isfinite(probs))


def test_backward_matches_numerical_gradient():
    params = init_params(n_in=4, n_hidden=6, n_out=3, seed=2)
    x, y = tiny_batch()
    probs, cache = forward(params, x)
    grads = backward(params, cache, y)

    eps = 1e-6
    for name, value in params.items():
        assert grads[name].shape == value.shape
        numerical = np.zeros_like(value)
        for i in np.ndindex(value.shape):
            original = value[i]
            value[i] = original + eps
            loss_plus = cross_entropy(forward(params, x)[0], y)
            value[i] = original - eps
            loss_minus = cross_entropy(forward(params, x)[0], y)
            value[i] = original
            numerical[i] = (loss_plus - loss_minus) / (2 * eps)
        assert np.allclose(grads[name], numerical, atol=1e-6), name
