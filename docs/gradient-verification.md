# 기울기 검증 로그

Tensor 역전파가 계산한 기울기를 각 입력 원소의 중앙차분 기울기와 비교했다. 중앙차분 간격은 `ε = 1e-5`다. 입력별 상대 오차는 두 기울기의 차이의 L2 노름을 각 기울기의 L2 노름의 합으로 나눈 값이다. 모든 입력의 상대 오차가 `1e-7` 미만이어야 통과한다.

## 실행 결과

저장소 루트에서 `uv run python scripts/gradient_check.py`를 실행했다.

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
[PASS] Shared intermediate | max relative difference 8.448e-11
All gradient checks passed | maximum 8.448e-11 < 1e-07
```

Linear는 입력, 가중치, 편향의 기울기를 각각 검사했다. ReLU는 0에서 떨어진 양수와 음수로 검증했다. Softmax는 출력마다 다른 가중치를 곱해 합산한 값을 미분했다.
