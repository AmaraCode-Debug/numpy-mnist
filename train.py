import argparse

import numpy as np

from data import load_mnist
from model import backward, cross_entropy, forward, init_params


def accuracy(params, x, y_onehot):
    probs, _ = forward(params, x)
    return np.mean(probs.argmax(axis=1) == y_onehot.argmax(axis=1))


def train(x_train, y_train, x_test, y_test, lr, epochs, batch_size, seed):
    params = init_params(seed=seed)
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train))
        for start in range(0, len(x_train), batch_size):
            batch = order[start:start + batch_size]
            _, cache = forward(params, x_train[batch])
            grads = backward(params, cache, y_train[batch])
            for name in params:
                params[name] -= lr * grads[name]

        train_loss = cross_entropy(forward(params, x_train)[0], y_train)
        test_acc = accuracy(params, x_test, y_test)
        history.append((epoch, train_loss, test_acc))
        print(f"epoch {epoch:2d}  loss {train_loss:.4f}  test acc {test_acc:.4f}")

    return params, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="weights.npz")
    args = parser.parse_args()
    print(vars(args))

    x_train, y_train, x_test, y_test = load_mnist()
    params, history = train(x_train, y_train, x_test, y_test, args.lr, args.epochs, args.batch_size, args.seed)
    np.savez(args.out, history=np.array(history), **params)
    print(f"saved weights to {args.out}")


if __name__ == "__main__":
    main()
