# XOR Weight Initialization Experiment

Zero, Random, He initialization을 적용했을 때 XOR의 training loss가 어떻게 달라지는지 비교했다.

## 실험 설정

- Input은 XOR truth table의 네 행이며, target label은 `[0, 1, 1, 0]`이다.
- Model은 `Linear(2, 8) → ReLU → Linear(8, 2)`이고, 두 Linear layer의 weight에 같은 initialization을 적용했다. Bias의 initial value는 모두 0이다.
- Mean cross-entropy loss를 사용하고, SGD의 learning rate를 `0.5`로 설정했다. 매 epoch에 전체 input을 사용해 parameter를 한 번 갱신했다. 총 100 epoch를 실행했다.
- 각 실행에서 NumPy random number generator의 seed는 `42`였다. Random과 He는 같은 standard normal sample에 서로 다른 standard deviation을 적용한다. 첫 Linear layer의 fan-in이 2이므로 두 방식에서 첫 layer의 weight는 같고, 두 번째 Linear layer에서 He의 standard deviation은 `0.5`다.
- Epoch 0은 첫 parameter update 전이며, 이후 점은 각 epoch의 parameter update 후 전체 input에서 측정했다.

## Loss Curve

![Zero, Random, He initialization의 XOR cross-entropy loss와 첫 20 epoch 확대](../figures/initialization-loss.png)

| Initialization | Epoch 0 | Epoch 5 | Epoch 20 | Epoch 50 | Epoch 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero | 0.693147 | 0.693147 | 0.693147 | 0.693147 | 0.693147 |
| Random | 1.190675 | 0.574027 | 0.428613 | 0.231913 | 0.060526 |
| He | 0.847098 | 0.613004 | 0.451314 | 0.222786 | 0.059261 |

Zero에서는 모든 hidden unit의 activation과 ReLU gradient가 0이어서 hidden layer와 output layer의 weight가 갱신되지 않았다. 두 class의 sample 수가 같아 output bias의 gradient도 상쇄됐다. Output probability는 class마다 0.5에 머물렀고, loss는 50 epoch 후에도 `ln(2)`였다.

## Initial Loss Reduction

![Initial loss에서 epoch 1, 5, 20의 loss를 뺀 값. 세 시점에서 Random의 loss reduction이 가장 크다.](../figures/initialization-loss-reduction.png)

각 initialization의 epoch 0 loss에서 해당 시점의 loss를 빼서 loss reduction을 계산했다. 첫 parameter update에서 Random의 loss는 `0.509660`, He의 loss는 `0.162542` 줄었다. 20 epoch까지의 loss reduction은 Random `0.762062`, He `0.395784`였다.

Epoch 50과 100의 loss는 He가 더 낮았다. He는 epoch 28에 XOR 네 행을 모두 맞혔고, epoch 77에 loss가 처음 `0.1` 아래로 내려갔다. 이 순서는 random seed `42`와 위 training settings에서 관측한 결과다. [XOR Classification](training-verification.md#xor-classification)

## 재현

Repository root에서 `uv run python scripts/compare_initialization.py`를 실행하면 `figures/initialization-loss.png`와 `figures/initialization-loss-reduction.png`가 생성된다. [Weight Initialization](weight-initialization.md)
