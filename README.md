# A6-1 NumPy로 만드는 작은 딥러닝 엔진

공식이 계산에 사용한 텐서를 그래프로 기억하고, 손실에서 출발해 각 입력값의 기울기를 역으로 계산한다. 학습 엔진은 NumPy로 구현하며 Matplotlib은 실험 그림에만 사용한다.

| 모듈 | 역할 |
|---|---|
| `engine/tensor.py` | 사칙연산·행렬 곱·축 합계의 순전파와 역전파 규칙 |
| `engine/autograd.py` | 계산 그래프를 역순으로 돌며 여러 경로의 미분 기여를 합산 |
| `engine/layers.py` | Linear, ReLU, Sigmoid, Softmax와 안정적인 손실 함수 |
| `engine/optimizers.py` | SGD 및 Adam. 매 배치의 업데이트 전 기울기 초기화 |
| `train_mnist.py` | gzip IDX 헤더·픽셀 직접 파싱, 1 epoch 학습과 별도 테스트 |

```bash
python -m pip install -r requirements.txt
python gradient_check.py
python train_xor.py
python train_mnist.py --download
```

MNIST는 최초 다운로드에 인터넷이 필요하고, 내려받은 원본은 Git에 포함하지 않았다. 이미 파일이 있다면 `--data`로 IDX gzip 4개가 있는 폴더를 지정한다.

```python
from engine.tensor import Tensor
x = Tensor([1., 3.], requires_grad=True)
loss = (x * x).sum()
loss.backward()
print(x.grad)  # [2. 6.]
```

## 검증 결과

- [기울기 검사 12개](reports/gradient-check.txt)에서 최대 상대오차는 **6.626×10⁻¹¹**로 기준 **10⁻⁷ 미만**을 충족했다. 작은 편향 벡터를 배치에 공유하는 연산, 비스칼라 Softmax, 여러 경로에서 재사용된 텐서를 확인했다.
- He 초기화는 XOR에서 11 epoch에 4개를 모두 맞혔고 100 epoch 손실은 0.00194였다. 표준정규 초기화는 18 epoch에 첫 성공을 기록했다.
- 0 초기화는 0·50·100 epoch의 손실이 모두 약 0.69315였으며, 100 epoch 정확도는 50%였다.
- MNIST는 셔플한 학습 12,000장으로 1 epoch 학습 후, 원래 테스트 10,000장 중 9,089장을 맞혀 **90.89%**였다.

| 초기화 | 5 epoch 손실 | 50 epoch 손실 | 100 epoch 손실 |
|---|---:|---:|---:|
| Zero | 0.69315 | 0.69315 | 0.69315 |
| Random | 0.72351 | 0.15278 | 0.01587 |
| He | 0.65583 | 0.04410 | 0.00194 |

[초기화 비교 그래프](figures/xor_initialization.png) · [XOR 측정값](figures/xor_metrics.json) · [MNIST 측정값](reports/mnist_metrics.json)

같은 시드·구조·옵티마이저에서 비교한 결과다. 초기화별 속도 순서를 다른 문제 전체에 일반화할 수 없다. 모든 가중치와 편향을 0으로 둔 이번 XOR에서는 ReLU 은닉층의 출력과 기울기가 모두 0으로 멈췄고 균형 잡힌 0/1 정답 때문에 출력 편향에도 방향 신호가 남지 않았다.

[학습 문서](study/learning-guide.md) · [동료평가 슬라이드](study/peer-review-slides.pdf)
