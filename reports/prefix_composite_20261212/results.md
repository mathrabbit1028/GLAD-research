# 합성 점수 0.5로 생성 조건을 수정한 결과

실험일: 2026년 12월 12일

## 변경한 조건

깊이 $n$의 대조 그래프를 생성할 때 정상 집합을 다음과 같이 수정했다.

$$
\pi_n(G)=Q\left(G\mid 1-\prod_{j=0}^{n-1}(1-s_j(G))\leq0.5\right).
$$

사용자가 선택한 경계 **0.5를 모든 깊이에 동일하게 적용**한다. 현재 head $s_n$은 생성 조건에 들어가지 않고 깊이 0에서는 조건 없이 $Q$에서 뽑는다. 각 head가 따로 0.5 이하인지 검사하던 이전 방식은 새 기본 경로에서 사용하지 않는다. 예를 들어 $s_0=s_1=0.4$이면 이전 조건은 통과하지만 새 합성 점수는 0.64여서 탈락한다.

합성 점수는 head를 추가하면 감소하지 않으므로, 고정된 앞쪽 가중치 아래에서 정상 집합은 깊어질수록 줄어든다. 합성 점수 경계를 정상 데이터의 분위수에 맞춰 이동시키지 않는다. 기존 개별 head의 logit 보정 방식은 유지했다.

기준 분포 $Q$, MCMC 이동, 시작점 선택, 40 epoch 학습, 학습 손실, 데이터 split과 seed를 유지하고 **생성의 판정 조건만 바꾼 뒤 모델 전체를 다시 학습**했다. 기존 checkpoint로 합성 점수만 다시 계산한 비교가 아니다. Test 평가는 양쪽 모두 동일한 최종 합성 점수 $1-\prod_{j=0}^{5}(1-s_j)$를 사용했다.

## 같은 test split의 성능

| 데이터 | Seed | 이전 AUROC | 수정 후 AUROC | 변화 |
|---|---:|---:|---:|---:|
| ENZYMES | 0 | 60.71% | 61.41% | +0.70%p |
| ENZYMES | 1 | 73.85% | 73.75% | −0.10%p |
| ENZYMES | 2 | 54.09% | 58.09% | +4.00%p |
| BZR | 0 | 65.43% | 74.28% | +8.84%p |

ENZYMES의 seed 평균±표준편차는 **62.88±10.06% → 64.42±8.25%**였다. AP는 ENZYMES 평균 98.68%→98.72%, BZR 84.39%→88.66%였다. ENZYMES test는 정상 10개·이상 500개로 이상 비율 자체가 98.04%이므로 AP만으로 성능을 해석하지 않는다. BZR test는 정상 33개·이상 86개다.

고정된 최종 합성 점수가 **0.5를 초과하면 이상**으로 판정한 결과는 다음과 같다. FPR은 정상 중 이상으로 잘못 판정한 비율, TPR은 실제 이상을 탐지한 비율이다.

| 데이터 | Seed | 이전 FPR → 수정 후 FPR | 이전 TPR → 수정 후 TPR |
|---|---:|---:|---:|
| ENZYMES | 0 | 50.0% → 40.0% | 50.8% → 51.8% |
| ENZYMES | 1 | 0.0% → 0.0% | 12.6% → 15.6% |
| ENZYMES | 2 | 50.0% → 60.0% | 55.8% → 66.2% |
| BZR | 0 | 30.3% → 42.4% | 50.0% → 70.9% |

BZR은 순위 분리와 이상 탐지율이 높아졌지만 고정 경계에서의 오탐도 증가했다. ENZYMES는 평균 AUROC가 소폭 높아졌으나 seed 간 차이가 크다. 이 3개 seed와 BZR 1회만으로 일반적인 개선을 주장하지 않는다.

평가 시 test를 prefix 조건으로 걸러내지 않았으며, 가중치나 보정값을 추가로 학습하지 않았다. 원본 데이터 hash, test index와 label, score 정의가 이전 평가와 같음을 확인했다. 수치 계산은 기존 float32 합성 점수를 그대로 사용했다. 원시 결과와 예측은 [test 평가 디렉터리](../../outputs/prefix_conditional/test_evaluation_composite_20261212/)에 있다.

## 생성과 구현 검증

최종 설정의 ENZYMES seeds 0·1·2와 BZR seed 0이 모두 여섯 단계를 완료했다. 각 단계에서 학습용 256개, 별도 평가 chain용 128개를 저장했다. 앞쪽 합성 점수 0.5를 통과하는 정상 시작점이 없어졌을 때는 조건을 완화하지 않고 실패하도록 유지했다.

3 epoch의 짧은 smoke 실행은 ENZYMES 깊이 2에서 가능한 정상 시작점이 0개가 되어 중단됐다. 실제 비교에 사용한 40 epoch 실행 네 개는 모두 완료됐다. 짧은 smoke 결과는 `outputs/prefix_conditional/composite_smoke_20261212/`에 실패 원인과 함께 남아 있다.

단위·통합 테스트 **26개가 통과**했다. 합성 점수와 개별 head 판정이 달라지는 사례, 0.5 경계 포함, 현재·미래 head 제외, 이전 가중치와 판정의 고정, 구·신 checkpoint 복원을 검사했다.

[전수 export 검증](export_audit.json)에서는 네 실행의 24개 단계·48개 checkpoint를 확인했다. 저장된 학습 그래프 6,144개, 평가 그래프 3,072개, 독립 rejection 채택 그래프 4,099개, **총 13,315개** 및 최종 chain 상태 640개가 모두 해당 합성 점수 조건을 통과했다. 원래 attribute 좌표로 저장한 값을 다시 표준화해도 판정 반전은 없었다. 이전 head의 가중치·보정값·출력 변화도 0이었다.

이전 실행과 split·정규화·$Q$·초기 모델이 같고, 조건이 아직 실질적으로 달라지지 않는 깊이 0과 1의 모델 및 저장 표본도 완전히 같음을 확인했다. 새 조건으로 생성 분포가 달라지는 깊이 2부터 학습 경로가 달라진다.

새 version 2 checkpoint에는 깊이별 `prefix_gates`가 저장된다. 생성 전용 CLI는 이를 복원한다. 기존 version 1 checkpoint는 당시의 개별 head 교집합을 그대로 복원하며, 두 버전으로 실제 생성 명령을 실행해 이를 확인했다. 기존 checkpoint의 의미를 소급해서 바꾸지 않았다.

생성의 변화율·정점 수 이동·자기상관·정상 커버리지는 [CSV](generation/stage_metrics.csv), [ENZYMES 그림](generation/enzymes_sampling_diagnostics.png), [BZR 그림](generation/bzr_sampling_diagnostics.png)에 있다. 저장 표본이 조건을 통과한다는 사실과 전역 조건부 분포에 충분히 섞였다는 주장은 구분한다.

## 실행 경로

새 기본 설정은 [prefix_conditional.yaml](../../configs/generation/prefix_conditional.yaml)의 `gate.mode: composite`, `gate.threshold: 0.5`다. 이전 조건의 재현용 설정은 [prefix_conditional_all_heads.yaml](../../configs/generation/prefix_conditional_all_heads.yaml)이다.

완료된 모델로 head 0–4의 합성 점수가 0.5 이하인 그래프를 생성하는 명령:

```bash
/home/mingeon/.conda/envs/agdiff/bin/python scripts/sample_prefix_graphs.py \
  --checkpoint outputs/prefix_conditional/enzymes_composite_20261212/seed_0/depth_4/model.pt \
  --depth 5 --draws 256 --burn-in 256 --device cuda:0 \
  --output outputs/prefix_conditional/composite_new_depth5
```

완료된 네 모델을 같은 test split에서 다시 평가하는 명령:

```bash
/home/mingeon/.conda/envs/agdiff/bin/python scripts/evaluate_prefix_conditional.py \
  --runs outputs/prefix_conditional/enzymes_composite_20261212 \
         outputs/prefix_conditional/bzr_composite_20261212 \
  --device cuda:0 \
  --output outputs/prefix_conditional/composite_test_again
```

출력 디렉터리는 새 경로여야 한다. 원래 실험과 checkpoint, 생성 데이터는 그대로 보존했다.
