# Adam Optimizer

Adam(Adaptive Moment Estimation)은 최근 gradient의 방향과 크기를 추적해 각 parameter element의 update를 조절하는 optimizer다. Gradient의 **first moment**로 update direction을 정하고, squared gradient의 **second raw moment**로 update magnitude를 조절한다. [Kingma and Ba (2015), §2](https://arxiv.org/pdf/1412.6980#page=2)

## Terminology

- **Exponential Moving Average (EMA)** — 최근 값에 더 큰 weight를 주는 moving average다. Decay rate가 1에 가까울수록 이전 값의 영향이 오래 남는다.
- **First Moment** — gradient의 mean이다. Adam은 gradient의 EMA로 이를 추정한다. Sign이 반대인 gradient는 EMA에서 서로 상쇄될 수 있다.
- **Second Raw Moment** — squared gradient의 mean이다. Adam은 squared gradient의 EMA로 이를 추정한다. Square를 취하면 sign과 관계없이 gradient magnitude가 반영된다.
- **Bias Correction** — moment를 0으로 초기화하면서 생기는 초기 EMA의 축소를 보정한다.

## Notation

Update 직전의 parameter를 $\theta_{t-1}$, batch loss를 $L_t$, 그 gradient를 $g_t = \nabla_\theta L_t(\theta_{t-1})$로 쓴다. $t$는 `step()` 호출 횟수이며 첫 update에서 1이다. 각 parameter tensor는 같은 shape의 moment array $m$과 $v$를 가지며, 두 array의 initial value는 0이다.

| Symbol | Argument | Default | Role |
| --- | --- | ---: | --- |
| $\alpha$ | `learning_rate` | `0.001` | Parameter update의 전체 scale을 정한다. |
| $\beta_1$ | `beta1` | `0.9` | Gradient EMA의 decay rate다. |
| $\beta_2$ | `beta2` | `0.999` | Squared gradient EMA의 decay rate다. |
| $\epsilon$ | `epsilon` | `1e-8` | Denominator가 0이 되는 것을 방지한다. |

## Moment Estimates

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

기본값에서 $m_t$는 이전 EMA를 90%, 현재 gradient를 10% 반영한다. $v_t$는 이전 EMA를 99.9%, 현재 squared gradient를 0.1% 반영한다. $g_t^2$는 elementwise square이므로 tensor의 각 element는 자신의 gradient history를 추적한다. [Kingma and Ba (2015), Algorithm 1](https://arxiv.org/pdf/1412.6980#page=2)

## Bias Correction

EMA가 0에서 시작하면 $t$번째 step에서 실제 관측값에 부여된 weight의 합은 $(1-\beta)\sum_{k=0}^{t-1}\beta^k = 1-\beta^t$다. 첫 step에서는 $m_1 = (1-\beta_1)g_1$과 $v_1 = (1-\beta_2)g_1^2$만 남는다. 각 EMA를 해당 weight의 합으로 나누면 첫 step의 corrected estimate는 $g_1$과 $g_1^2$가 된다. [Kingma and Ba (2015), §3](https://arxiv.org/pdf/1412.6980#page=3)

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t},
\qquad
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

## Parameter Update

$$
\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

Parameter는 $\hat{m}_t$의 sign과 반대 방향으로 이동한다. 최근 gradient magnitude가 크면 $\sqrt{\hat{v}_t}$가 커져 같은 $\hat{m}_t$에 대한 update가 작아진다. Square root와 division은 모두 elementwise이며, $\epsilon$은 square root 바깥에서 더한다. [Adam 구현](../src/optimizer.py#L79)

## Scalar Example

초기 parameter가 $\theta_0 = 1$이고 첫 batch loss가 $L_1(\theta) = \theta^2$이면 $g_1 = 2$다. 기본 hyperparameter를 사용하면 $m_1 = 0.2$, $v_1 = 0.004$이고, bias correction을 적용하면 $\hat{m}_1 = 2$, $\hat{v}_1 = 4$다. 따라서 첫 update에서 parameter는 약 $0.001$ 감소해 $0.999$가 된다.

```python
from src.optimizer import Adam
from src.tensor import Tensor

parameter = Tensor(1.0)
optimizer = Adam([parameter])

optimizer.zero_grad()
loss = parameter * parameter
loss.backward()
optimizer.step()

print(f"{parameter.data.item():.6f}")  # 0.999000
```
