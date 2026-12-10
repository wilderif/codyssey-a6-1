# NumPy AutoGrad Engine

NumPy로 forward pass, backward pass, parameter update를 구현한 학습용 프레임워크다. Numerical differentiation으로 gradient를 검사하고, XOR와 MNIST classification으로 학습을 검증한다.

## 설치와 실행

### Install Dependencies

```bash
uv sync
```

### Gradient Check

```bash
uv run python scripts/gradient_check.py
```

### Weight Initialization

```bash
uv run python scripts/compare_initialization.py
```

### XOR

```bash
uv run python scripts/train_xor.py
```

### MNIST

MNIST classification을 실행하려면 아래 네 파일을 `data/mnist/`에 내려받는다. Script는 gzip으로 압축된 IDX binary file을 직접 읽는다. 다른 directory에 받은 파일은 `--mnist-dir`로 지정할 수 있다.

```bash
mkdir -p data/mnist

for file in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    curl --fail --location --remove-on-error --output "data/mnist/$file.part" \
        "https://storage.googleapis.com/cvdf-datasets/mnist/$file" || break
    mv "data/mnist/$file.part" "data/mnist/$file" || break
done

uv run python scripts/train_mnist.py
```

## Module Structure

| 파일 | 역할 |
| --- | --- |
| `src/tensor.py` | NumPy array와 gradient를 저장하고, 연산할 때 backward callback을 computation graph에 연결한다. |
| `src/autograd.py` | Computation graph를 역순으로 순회하며 gradient를 누적하고, broadcasting으로 확장된 axis를 따라 gradient를 합산한다. |
| `src/layer.py` | Linear, ReLU, Sigmoid, Softmax와 Zero, Random, He, Xavier initialization을 제공한다. |
| `src/optimizer.py` | SGD와 Adam으로 parameter를 갱신하고 누적된 gradient를 0으로 설정한다. |
| `src/loss.py` | Classification logits에서 mean cross-entropy loss와 그 gradient를 계산한다. |

## 사용 예시

`Tensor` 연산의 결과에서 `backward()`를 호출하면 input tensor의 `grad`에 gradient가 누적된다.

```python
from src.tensor import Tensor

x = Tensor(3.0)
y = x * x + 2.0 * x
y.backward()
print(y.data.item(), x.grad.item())  # 15.0 8.0
```

학습할 때는 `optimizer.zero_grad()`로 parameter의 이전 gradient를 지우고, forward pass로 계산한 `loss`에서 `loss.backward()`를 호출한 뒤 `optimizer.step()`을 실행한다.

## 검증 결과

| 검증 | 결과 |
| --- | --- |
| Gradient check | 12개 case 통과, 최대 relative difference `8.448e-11` |
| XOR · He · SGD | Epoch 28에 accuracy 100%, epoch 100에 loss `0.059261` |
| XOR · Zero · SGD | 50 epoch 후에도 loss `0.693147` |
| MNIST · Adam | 1 epoch 후 공식 test set 10,000개에서 accuracy 95.61% |

[Gradient Check Log](docs/gradient-verification.md)

[Weight Initialization Experiment](docs/initialization-experiment.md)

[Adam Optimizer](docs/adam-optimizer.md)

[XOR and MNIST Training Verification](docs/training-verification.md)
