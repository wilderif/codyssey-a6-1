# XOR and MNIST Training Verification

NumPy로 구현한 프레임워크에서 forward pass, cross-entropy loss, backward pass, parameter update가 함께 동작하는지 확인했다. SGD로 XOR를 학습하고, Adam으로 MNIST를 1 epoch 학습해 test accuracy를 측정했다. 두 실행 모두 random seed `42`를 사용했다.

## XOR Classification

XOR truth table의 네 행 `(0, 0)`, `(0, 1)`, `(1, 0)`, `(1, 1)`의 target label은 각각 `0`, `1`, `1`, `0`이다. `Linear(2, 8) → ReLU → Linear(8, 2)` model의 weight에 He initialization을 적용했다. SGD의 learning rate는 `0.5`이며, 매 epoch 네 input을 모두 사용해 parameter를 한 번 갱신했다. Epoch 0의 값은 첫 parameter update 전에 측정했다.

![He initialization과 SGD를 사용한 XOR accuracy curve. Epoch 28에 네 input을 모두 맞혔다.](../figures/xor-accuracy.png)

| Epoch | Cross-entropy loss | Accuracy |
| ---: | ---: | ---: |
| 0 | 0.847098 | 50% |
| 28 | 0.395619 | 100% |
| 77 | 0.098697 | 100% |
| 100 | 0.059261 | 100% |

Epoch 28에 처음으로 네 행을 모두 맞혀 accuracy 95% 기준을 넘겼다. Epoch 29에 한 행을 틀렸고, epoch 30부터는 accuracy 100%를 유지했다. Loss도 epoch 77에 처음 `0.1` 미만으로 내려가 100 epoch 이내에 두 기준을 충족했다.

## MNIST Classification

MNIST의 28×28 grayscale image 60,000장으로 학습하고 공식 test set의 image 10,000장으로 평가했다. Gzip으로 압축된 IDX file에서 pixel과 label을 읽었다. 각 image를 784개 element로 펼친 뒤 pixel value를 255로 나눴다. Model은 `Linear(784, 64) → ReLU → Linear(64, 10)`이며, He initialization과 Adam learning rate `0.003`, batch size `64`를 사용했다. [MNIST Dataset](https://github.com/cvdfoundation/mnist#download)

| Epochs | Mean training loss | Correct predictions | Test accuracy |
| ---: | ---: | ---: | ---: |
| 1 epoch | 0.257337 | 9,561 / 10,000 | **95.61%** |

1 epoch 후 accuracy 80% 기준을 충족했다. 아래 그림의 위 행은 test set의 첫 6장이고, 아래 행은 dataset 순서대로 고른 첫 misclassification 6건이다. 각 image에 표시된 `True`는 target label, `Pred`는 model prediction이다.

![MNIST test set의 target label과 model prediction. 위에는 첫 6개 test image, 아래에는 첫 6개 misclassification이 있다.](../figures/mnist-predictions.png)

## 재현

Repository root에서 아래 명령을 실행한다. MNIST IDX file을 내려받는 방법은 README에 있다. [설치와 실행](../README.md#설치와-실행)

```bash
uv run python scripts/train_xor.py
uv run python scripts/train_mnist.py
uv run python scripts/plot_training_verification.py
```
