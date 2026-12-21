import numpy as np
from sklearn.datasets import fetch_openml

NUM_CLASSES = 10


def one_hot(labels, num_classes=NUM_CLASSES):
    encoded = np.zeros((len(labels), num_classes))
    encoded[np.arange(len(labels)), labels] = 1.0
    return encoded


def load_mnist(test_size=10000):
    # The first download takes a minute; after that sklearn reads it from its cache in the home folder.
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    x = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(np.int64)

    # OpenML keeps the original order: the last 10,000 images are the official test set.
    x_train, x_test = x[:-test_size], x[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]
    return x_train, one_hot(y_train), x_test, one_hot(y_test)
