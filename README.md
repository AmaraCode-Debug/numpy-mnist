# numpy-mnist

A two-layer neural network written from scratch in NumPy that reads handwritten digits. No PyTorch, no TensorFlow: the forward pass, the loss and backpropagation are all plain matrix math. It reaches 97.2% accuracy on the MNIST test set.

![Loss and test accuracy per epoch](docs/loss_curve.png)

## How to run

Python 3.11. The first run downloads MNIST through scikit-learn and caches it.

```
pip install -r requirements.txt
python train.py --lr 0.1 --epochs 10
python plots.py
python predict.py my_digit.png
python -m pytest
```

`predict.py` takes any image of a single digit. A black digit on a white background, drawn in Paint, works: the script inverts it to match MNIST.

## How it works

- 784 inputs (28x28 pixels scaled to 0..1) -> 64 hidden units with ReLU -> 10 outputs with softmax.
- Weights start with He initialization, so ReLU activations don't shrink or blow up at the start.
- Softmax subtracts the row maximum before `exp()`, which stops overflow on large values.
- Loss is cross-entropy averaged over the batch. Its gradient with respect to the logits is just `predicted - true`, which is where backpropagation starts.
- Training is mini-batch gradient descent, batch size 64, data shuffled every epoch.
- `tests/test_model.py` checks `backward()` against a numerical gradient: it nudges every weight by 1e-6 and compares the change in loss with the analytic gradient.

## Results

Same seed, 10 epochs, batch size 64, about a minute per run on a laptop CPU.

| Learning rate | Test accuracy after epoch 1 | Test accuracy after epoch 10 | Final train loss |
|---|---|---|---|
| 0.01 | 88.0% | 93.6% | 0.238 |
| 0.1 | 93.5% | 97.2% | 0.066 |
| 0.5 | 95.9% | 97.5% | 0.025 |

0.01 is still improving after 10 epochs; it's just slow. 0.5 gets there fastest but jumps around: its loss went up at epochs 4, 6 and 8. 0.1 is the steady middle and is the default.

![Confusion matrix](docs/confusion_matrix.png)

The most common mistakes are 3 read as 5 (18 times), 7 read as 2 (14 times), and 4 and 9 confused with each other (12 each way). Some of the digits it gets wrong are hard for a person too:

![Misclassified test digits](docs/misclassified.png)

## Notes from building it

- The gradient check was the most useful test. Backprop bugs don't crash anything, they just train badly, so comparing every gradient with a numerical one (to within 1e-6) is the only way to be sure `backward()` is right.
- Softmax followed by cross-entropy makes the output gradient just `predicted - true`, which keeps `backward()` short.
- A learning rate of 0.5 reached the best accuracy but its loss went up three times in ten epochs. 0.01 was smooth but still far from done. 0.1 was the best trade-off.
- A plain softmax overflows on large values. Subtracting the row maximum avoids that without changing the result, and there's a test that feeds it huge logits.

## Known limits

- One hidden layer and no convolutions, so it can't use the fact that nearby pixels belong together. A small CNN gets above 99%.
- No regularization or learning-rate schedule.
- `predict.py` expects one centered digit. Off-center or thin drawings are often wrong, because MNIST digits are centered and fairly thick.
