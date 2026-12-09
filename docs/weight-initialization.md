# Weight Initialization

Weight initialization은 학습을 시작하기 전에 각 layer의 weight를 정하는 방법이다. Weight의 initial value는 같은 layer의 hidden unit이 서로 다른 feature를 학습할 수 있는지, 그리고 forward pass의 activation과 backward pass의 gradient가 여러 layer를 지나며 얼마나 커지거나 작아지는지에 영향을 준다.

## Terminology

- **Symmetry Problem** — 여러 hidden unit이 같은 방식으로 갱신되어 동일한 feature만 학습하는 문제다.
- **Vanishing Activation** — forward pass에서 layer를 거칠수록 activation magnitude가 점점 작아지는 문제다.
- **Exploding Activation** — forward pass에서 layer를 거칠수록 activation magnitude가 점점 커지는 문제다.
- **Vanishing Gradient** — backward pass에서 layer를 거칠수록 gradient magnitude가 점점 작아지는 문제다.
- **Exploding Gradient** — backward pass에서 layer를 거칠수록 gradient magnitude가 점점 커지는 문제다.

## Notation

Linear layer의 forward pass를 $Z = XW + b$로 쓴다. Input $X$의 shape이 $(B, n_{\mathrm{in}})$이면 weight matrix $W$의 shape은 $(n_{\mathrm{in}}, n_{\mathrm{out}})$이고, bias $b$의 shape은 $(n_{\mathrm{out}},)$이다.

- $B$는 batch size다.
- $n_{\mathrm{in}}$은 output unit 하나에 연결된 input 개수이며 **fan-in**이라고 한다.
- $n_{\mathrm{out}}$은 input 하나에서 연결되는 output unit 개수이며 **fan-out**이라고 한다.
- $\mathcal{N}(\mu, \sigma^2)$는 mean이 $\mu$이고 variance가 $\sigma^2$인 normal distribution을 뜻한다. NumPy의 `Generator.normal`에서 `loc`은 mean, `scale`은 standard deviation $\sigma$다. [NumPy 문서](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html)

## Zero Initialization

$$
W_{ij} = 0
$$

모든 weight와 bias가 0이면 같은 layer의 hidden unit은 동일한 input에 대해 같은 activation으로 시작한다. Unit 사이의 연결과 parameter에 symmetry가 있으면 gradient와 parameter update도 동일하게 유지되어 unit마다 서로 다른 feature를 학습하기 어렵다. ReLU의 backward pass가 input 0에서 gradient를 0으로 처리하면, initial weight가 모두 0인 hidden layer의 weight gradient도 0이 된다. 과제에서는 이 설정을 학습이 정체되는 비교 기준으로 사용한다. [Deep Learning, 8.4 Parameter Initialization Strategies](https://www.deeplearningbook.org/contents/optimization.html)

## Random Initialization

$$
W_{ij} \sim \mathcal{N}(0, 1)
$$

각 weight는 standard normal distribution에서 뽑은 independent sample이다. Hidden unit이 서로 다른 weight vector로 시작하므로 symmetry가 깨진다. 각 weight의 variance는 layer size와 관계없이 1이다. 고정된 input $x$와 bias $b$에 대해 output unit 하나의 pre-activation을 $z_j = \sum_i x_i W_{ij} + b_j$라고 하면, initial weight에 대한 variance는 $\operatorname{Var}_{W}(z_j \mid x) = \sum_i x_i^2$이다. Input feature의 magnitude가 비슷하면 fan-in이 커질수록 이 값도 커진다. 큰 pre-activation은 Sigmoid나 Tanh를 saturation regime에 들어가게 해 gradient를 작게 만들 수 있다. [Deep Learning, 8.4 Parameter Initialization Strategies](https://www.deeplearningbook.org/contents/optimization.html)

## He Initialization

$$
W_{ij} \sim \mathcal{N}\!\left(0,\frac{2}{n_{\mathrm{in}}}\right),
\qquad
\sigma = \sqrt{\frac{2}{n_{\mathrm{in}}}}
$$

ReLU를 사용하는 layer에 맞춘 initialization이다. Pre-activation $z$가 0을 중심으로 한 symmetric distribution을 따르면 $\mathbb{E}[\operatorname{ReLU}(z)^2] = \tfrac{1}{2}\mathbb{E}[z^2]$이다. 즉, ReLU를 통과한 값의 second moment가 절반으로 줄어든다. Fan-in으로 나눠 여러 input을 더할 때 커지는 signal magnitude를 조정하고, variance에 2를 곱해 ReLU로 줄어드는 second moment를 보정한다. [He et al. (2015), §2.2](https://arxiv.org/pdf/1502.01852#page=4)

## Xavier Initialization

$$
W_{ij} \sim \mathcal{N}\!\left(0,\frac{2}{n_{\mathrm{in}}+n_{\mathrm{out}}}\right),
\qquad
\sigma = \sqrt{\frac{2}{n_{\mathrm{in}}+n_{\mathrm{out}}}}
$$

Glorot initialization이라고도 한다. 학습 초기의 activation function이 linear regime에서 동작한다고 가정하면, forward pass에서 activation의 variance를 유지하는 조건은 $n_{\mathrm{in}}\operatorname{Var}(W_{ij}) \approx 1$이고, backward pass에서 gradient의 variance를 유지하는 조건은 $n_{\mathrm{out}}\operatorname{Var}(W_{ij}) \approx 1$이다. Xavier는 fan-in과 fan-out의 arithmetic mean을 써서 두 조건을 절충한다. 과제에서는 Sigmoid나 Tanh를 사용하는 layer에 적용할 normal distribution 버전을 구현한다. [Glorot and Bengio (2010), §4.2](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf#page=5)

## NumPy에서 weight 만들기

예시는 input 64개와 output 32개를 연결하는 Linear layer에 적용한다. 아래 표의 variance와 standard deviation은 각 weight를 뽑는 distribution의 값이다.

| Initialization | Variance | Standard deviation | Example standard deviation |
| --- | ---: | ---: | ---: |
| Zero | $0$ | $0$ | $0$ |
| Random | $1$ | $1$ | $1$ |
| He | $2/n_{\mathrm{in}}$ | $\sqrt{2/n_{\mathrm{in}}}$ | $0.1768$ |
| Xavier | $2/(n_{\mathrm{in}}+n_{\mathrm{out}})$ | $\sqrt{2/(n_{\mathrm{in}}+n_{\mathrm{out}})}$ | $0.1443$ |

```python
import numpy as np

fan_in, fan_out = 64, 32
shape = (fan_in, fan_out)
rng = np.random.default_rng(42)

zero = np.zeros(shape)
random = rng.standard_normal(size=shape)
he = rng.normal(loc=0.0, scale=np.sqrt(2.0 / fan_in), size=shape)
xavier = rng.normal(loc=0.0, scale=np.sqrt(2.0 / (fan_in + fan_out)), size=shape)
```

## 과제의 비교 실험

같은 model architecture, dataset, training settings에서 Zero, Random, He의 loss curve를 비교한다. Bias의 initial value도 공통으로 두고 random seed를 기록한다. Zero의 loss가 50 epoch 후에도 감소하지 않는지 확인한다. He의 성공 기준은 100 epoch 이내에 loss가 $0.1$ 미만이거나 accuracy가 $95\%$ 이상인 것이다. Xavier는 필수 구현 항목이며 비교 실험에는 선택으로 포함할 수 있다.
