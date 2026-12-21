import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import load_mnist
from model import forward


def load_weights(path):
    saved = np.load(path)
    params = {name: saved[name] for name in ("W1", "b1", "W2", "b2")}
    return params, saved["history"]


def plot_loss(history, out_dir):
    epochs, losses, accs = history[:, 0], history[:, 1], history[:, 2]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(epochs, losses, marker="o")
    left.set_xlabel("epoch")
    left.set_ylabel("train loss")
    right.plot(epochs, accs * 100, marker="o", color="tab:green")
    right.set_xlabel("epoch")
    right.set_ylabel("test accuracy (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=120)
    plt.close(fig)


def plot_confusion(true_labels, predicted, out_dir):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (true_labels, predicted), 1)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(matrix, cmap="Blues")
    for i in range(10):
        for j in range(10):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=8, color=color)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=120)
    plt.close(fig)


def plot_mistakes(x_test, true_labels, predicted, out_dir, count=12):
    wrong = np.where(true_labels != predicted)[0][:count]
    fig, axes = plt.subplots(2, 6, figsize=(10, 4))
    for ax, index in zip(axes.flat, wrong):
        ax.imshow(x_test[index].reshape(28, 28), cmap="gray")
        ax.set_title(f"true {true_labels[index]}, got {predicted[index]}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "misclassified.png"), dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights.npz")
    parser.add_argument("--out-dir", default="docs")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    params, history = load_weights(args.weights)
    _, _, x_test, y_test = load_mnist()
    probs, _ = forward(params, x_test)
    true_labels = y_test.argmax(axis=1)
    predicted = probs.argmax(axis=1)

    plot_loss(history, args.out_dir)
    plot_confusion(true_labels, predicted, args.out_dir)
    plot_mistakes(x_test, true_labels, predicted, args.out_dir)
    print(f"saved 3 images to {args.out_dir}/")


if __name__ == "__main__":
    main()
