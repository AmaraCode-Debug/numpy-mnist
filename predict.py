import argparse

import numpy as np
from PIL import Image

from model import forward
from plots import load_weights


def load_digit(path):
    image = Image.open(path).convert("L").resize((28, 28))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    # MNIST digits are white on black; a drawing in Paint is usually black on white.
    if pixels.mean() > 0.5:
        pixels = 1.0 - pixels
    return pixels.reshape(1, 784)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--weights", default="weights.npz")
    args = parser.parse_args()

    params, _ = load_weights(args.weights)
    probs, _ = forward(params, load_digit(args.image))
    digit = int(probs.argmax())
    print(f"predicted {digit} ({probs[0, digit] * 100:.1f}% sure)")


if __name__ == "__main__":
    main()
