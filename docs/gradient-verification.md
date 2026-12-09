# Gradient Check Log

`Tensor`의 backward pass로 계산한 analytic gradient를 각 input element에 대해 central difference로 구한 numerical gradient와 비교했다. Central difference의 step size는 `ε = 1e-5`다. 각 input의 relative difference는 두 gradient의 차이의 L2 norm을 각 gradient의 L2 norm의 합으로 나눈 값이다. 모든 input의 relative difference가 `1e-7` 미만이어야 통과한다.

## 실행 결과

Repository root에서 `uv run python scripts/gradient_check.py`를 실행했다.

```text
[PASS] Addition with broadcasting | max relative difference 4.356e-12
[PASS] Subtraction with broadcasting | max relative difference 6.594e-12
[PASS] Multiplication with broadcasting | max relative difference 5.531e-12
[PASS] Division with broadcasting | max relative difference 2.882e-11
[PASS] Matrix multiplication | max relative difference 5.670e-12
[PASS] Vector dot product | max relative difference 2.508e-12
[PASS] Linear | max relative difference 8.043e-12
[PASS] ReLU | max relative difference 1.925e-12
[PASS] Sigmoid | max relative difference 2.392e-11
[PASS] Softmax | max relative difference 6.497e-12
[PASS] Cross-entropy | max relative difference 8.027e-12
[PASS] Shared intermediate | max relative difference 8.448e-11
All gradient checks passed | maximum 8.448e-11 < 1e-07
```

Linear는 input, weight, bias의 gradient를 각각 검사했다. ReLU는 0에서 떨어진 positive input과 negative input으로 검증했다. Softmax는 output마다 다른 weight를 곱한 weighted sum의 gradient를 계산했다. Cross-entropy loss는 서로 다른 target label을 가진 두 sample의 logits에 대한 gradient를 검사했다.
