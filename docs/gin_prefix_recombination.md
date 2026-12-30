# 정상 그래프의 구조를 고정하고 속성의 결합을 바꾸는 대조군 생성

2026년 12월 18일 · [이전 MCMC 설계](gin_scale_controlled_anomaly_proposal.md) · [실험 보고서](../reports/prefix_recombination_20261218/results.md)

## 연구 질문

정상 그래프에서 관찰한 값과 연결 구조를 그대로 두고, **어떤 속성이 어느 이웃과 만나는지**만 바꾸면 다음 GIN 층에 새로운 구분 신호가 생기는가? 예를 들어 같은 차수의 정점 두 개에 서로 다른 속성이 있을 때 두 속성을 맞바꾸면 정점 수, 간선, 차수, 전체 속성 목록이 그대로다. 두 정점의 이웃 구성이 다르면 이웃이 받는 메시지는 달라진다.

이 방법은 정상 그래프를 조건으로 한 무작위 재배치 모형이다. 새 그래프는 원본과 같은 인접행렬 $A$와 다른 속성 행렬 $X'$를 가진다. 독립 Gaussian 속성, Bernoulli 간선, 가변 크기 분포, MCMC 이동과 burn-in을 모두 제거한다. 생성기의 표본 공간은 관측된 구조 위의 재배치로 한정된다.

## 기존 생성기의 문제

[이전 실험](../reports/prefix_quantile_20261218/results.md)의 네 실행에서 깊이 1–5의 독립 제안 20,480개 중 3개만 통과했다. 정상에서 출발한 MCMC 표본들은 경계를 모두 통과했지만 다음 문제가 남았다.

- **생성 과정의 흔적**이 강하다. BZR fit 정상 204개는 모두 연결돼 있지만 깊이 2의 학습용 대조 그래프 256개는 모두 비연결이었다. ENZYMES 깊이 5에서는 그래프별로 fit의 속성별 최솟값과 최댓값을 벗어나는 정점 비율이 세 seed 평균 약 45.5%였다. [표본 통계](../reports/prefix_recombination_20261218/previous_diagnostics.csv)
- **이전 점수에 구분 정보가 남는다.** 같은 경계를 통과한 validation 정상과 별도 생성 대조군을 이전 합성 점수만으로 분류했을 때 20건 중 18건에서 AUROC가 0.9를 넘었다. 정상 영역 안에서도 대조군이 특정 점수 구간에 몰릴 수 있다. [점수별 진단](../reports/prefix_recombination_20261218/previous_separation.csv)

두 현상은 모델이 쉬운 단서를 쓸 수 있다는 증거다. 기존 모델이 실제로 어느 단서를 얼마나 사용했는지는 이 비교만으로 확정할 수 없다.

## 고정하는 부분

입력 MLP와 메시지 전달 5층, 총 6개 head, 정상과 대조군의 동일 가중치 BCE, 단계별 동결, head별 logit 보정, split과 seed는 이전과 같다. 깊이 $n$을 학습하기 전에 고정된 head로만 다음 조건을 검사한다.

$$
S_{n-1}(G)=1-\prod_{j=0}^{n-1}(1-s_j(G)),\qquad
\tau_{n-1}=\operatorname{Quantile}_{0.95}\{S_{n-1}(H):H\in D_{\mathrm{cal}}\}.
$$

원본과 후보 모두 $S_{n-1}\leq\tau_{n-1}$을 만족해야 한다. 깊이 0은 무조건 통과다. $D_{\mathrm{cal}}$은 내부 정상 보정 집합이며 fit 원본과 분리한다. 후보를 고를 때 현재 head, 미래 head, 외부 validation, 실제 이상, test를 참조하지 않는다. 마지막 평가는 전체 test의 $S_5$와 $S_5>\tau_5$를 사용한다.

## 깊이에 따라 무엇을 바꾸는가

**깊이 0.** 첫 head는 이웃을 볼 수 없다. 원본 $X$의 각 열을 정점 축에서 독립적으로 섞어 열별 관측값 전체를 보존하면서 한 행 안의 속성 결합을 바꾼다. $X^\top X$가 달라져야 채택한다. 한 열뿐이거나 변화가 불가능한 원본은 건너뛴다.

**깊이 1 이상.** 각 후보마다 $p\sim U(0,1)$을 뽑고 각 정점을 확률 $p$로 선택한다. 선택한 정점 중 차수가 같은 정점끼리만 속성 행 전체를 무작위 순열로 재배치한다. 행을 분해하거나 새 값을 합성하지 않는다. 원본과 $X^\top A X$가 다른지 확인한다. 두 모멘트는 동시 정점 재번호화에 불변이므로 차이가 있으면 단순 재번호화로 얻은 복사본을 배제할 수 있다. 부동소수점 비교에는 상대 오차 $10^{-9}$와 절대 오차 $10^{-10}$을 쓴다. 이 검사는 보수적이어서 실제로 다른 후보도 버릴 수 있다.

깊이 1 이상에서는 $(\deg v,x_v)$의 다중집합과 $A$ 전체가 보존된다. 따라서 $h^0$의 순열 불변 readout은 계산 오차 범위에서 유지된다. 더 깊은 표현이나 각 connected component의 속성 구성까지 동일하다는 보장은 없다.

## 통과한 후보 중 이전 점수가 가까운 것을 고른다

fit 정상을 같은 순서로 절반씩 나눠 학습용과 생성 진단용 원본을 분리한다. 각 집합에서 조건을 통과한 원본을 무작위 순서로 한 번씩 방문하고, 필요한 수가 모일 때까지 순서를 다시 섞어 반복한다. 매 방문은 최초 원본에서 시작한다. 깊이 0에서는 후보 1개, 이후에는 16개를 만들고 위 조건과 이전 점수 경계를 검사한다. 같은 출력 묶음에서 원본이나 저장한 그래프와 tensor가 완전히 같은 후보를 제외한다.

깊이 0과 1에서는 첫 유효 후보를 쓴다. 깊이 $n\geq2$에서는 각 점수 $z$의 기준 순위 $R_z(t)$를 해당 원본 집합에서 $z<t$인 비율과 $z\leq t$인 비율의 평균으로 정의한다. 원본 $H$와 후보 $G$ 사이에서

$$
\delta_z=|R_z(z(G))-R_z(z(H))|,\qquad
L(H,G)=\tfrac12\delta_{S_{n-1}}+\tfrac{1}{2n}\sum_{j<n}\delta_{s_j}
$$

가 가장 작은 후보를 택한다. 동점이면 먼저 제안된 것을 고른다. **순위는 통과한 후보 사이의 선택 기준**이다. 새로운 점수 경계를 학습하지 않는다. 순위가 가까운 표본을 우선하는 방식이 전체 분포의 일치나 다음 층의 분리 가능성을 보장하지는 않는다.

방문당 최대 1개를 저장한다. 방문 예산은 요청 개수의 8배다. 원본에 따라 가능한 재배치 수와 통과율이 달라 원본별 채택 편향이 생길 수 있다. 예산이 소진되거나 두 집합 중 하나가 비면 실패로 기록하고 중단한다. 경계 완화, 복제 채우기, 다른 생성기로의 전환은 하지 않는다.

## 비교와 반증

1. 이전 95백분위수 MCMC, 재배치 후 첫 유효 후보를 택하는 방식(`selection: random`), 순위 매칭 방식(`selection: match`)을 같은 split에서 전체 재학습한다. 두 재배치 방식은 깊이 0과 1에서 일치해야 한다.
2. 생성 표본의 구조와 속성 제약을 원본별로 전수 검사한다. 원본 수와 변경한 정점 수, 중복 수, 이전 경계 통과 여부를 기록한다.
3. 해당 경계를 통과한 validation 정상과 별도 대조군을 비교한다. 이전 점수의 방향 보정 AUROC $\max(a,1-a)$가 0.5에 가까워지는지, 현재 head가 새로 구분하는지 본다. 둘 다 0.5에 가까우면 학습 신호 자체가 약해졌을 가능성이 있다.
4. 실제 이상 탐지의 AUROC와 AP, 최종 경보의 오탐률과 탐지율을 별도로 비교한다. 정상 구조를 그대로 재사용하므로 순수한 구조 이상이나 새 그래프 크기를 포괄할 수 없다. 이 제약으로 실제 탐지 성능이 나빠질 수 있다.

## 실행

```bash
py=/home/mingeon/.conda/envs/agdiff/bin/python
out=outputs/prefix_conditional/recombination_20261218
cfg=configs/generation/prefix_recombination.yaml
"$py" scripts/run_prefix_conditional.py --config "$cfg" --dataset ENZYMES --seeds 0 1 2 --device cpu --output "$out/enzymes"
"$py" scripts/run_prefix_conditional.py --config "$cfg" --dataset BZR --seeds 0 --device cpu --output "$out/bzr"
"$py" scripts/evaluate_prefix_conditional.py --runs "$out/enzymes" "$out/bzr" --device cpu --output "$out/test" \
  --baseline outputs/prefix_conditional/q95_20261218/test/results.json
"$py" scripts/sample_prefix_graphs.py --checkpoint "$out/enzymes/seed_0/depth_4/model.pt" \
  --depth 5 --draws 256 --device cpu --output "$out/fresh"
```

학습과 평가에는 새 출력 경로를 지정한다. 생성 전용 명령은 checkpoint에 저장된 전체 fit 집합에서 해당 경계를 통과한 원본을 쓴다. 표본은 `graphs.pt`에, 원본의 데이터셋 index와 선택 정보는 같은 순서의 `trace.json`에 저장한다.
