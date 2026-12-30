# 정상 그래프의 속성 재배치로 만든 대조군은 무엇을 바꿨나

2026년 12월 18일 · [제안서](../../docs/gin_prefix_recombination.md) · [생성기 구현](../../src/generation/prefix_conditional/recombination.py) · [학습 설정](../../configs/generation/prefix_recombination.yaml)

**정상 원본의 구조와 관측값을 보존하면 생성 과정이 남기는 단서는 크게 줄어든다. 그러나 이번 재배치 모델의 실제 이상 탐지 AUROC는 두 데이터셋 모두 하락했다.** 이전 점수에 가까운 후보를 고를수록 바뀌는 정점 수도 줄어들었다. 실험 결과에 따르면 이전 점수의 차이만 최소화하는 것은 다음 층에 유용한 대조군을 고르는 데 충분하지 않다.

## 1. 생성기만 교체한 비교

이전 95백분위수 모델을 그대로 두고 깊이 1–5마다 세 방식으로 만든 평가용 그래프 128개씩을 비교했다. 각 비교에서 보정 경계, 사용 가능한 fit 원본, 통과한 validation 정상, 난수 seed를 같게 했다. 아래는 ENZYMES seed 0·1·2와 BZR seed 0의 총 20개 단계별 지표를 단순 평균한 값이다.

| 고정된 모델에 줄 대조군 | 이전 합성 점수의 방향 보정 AUROC | 이전 점수 KS 거리 | 기존 현재 head의 AUROC |
|---|---:|---:|---:|
| 기존 MCMC | 0.943 | 0.855 | 0.936 |
| 속성 재배치 후 첫 유효 후보 | 0.628 | 0.327 | 0.632 |
| 속성 재배치 후 순위 매칭 | 0.607 | 0.312 | 0.580 |

방향 보정 AUROC는 $\max(a,1-a)$로, 점수의 방향을 뒤집어도 구분 가능한지를 본다. 0.5에 가까우면 한 점수로 순위를 매기기 어렵다. KS 거리는 두 경험 누적분포의 최대 차이이며 0에 가까울수록 비슷하다. 현재 head의 AUROC는 생성 표본을 양성으로 둔 원래 방향이다. 이 비교의 현재 head는 모두 MCMC로 학습되어 있다.

[고정 모델 비교 CSV](frozen_comparison.csv)에서 MCMC 대비 순위 매칭의 이전 점수 AUROC와 KS 거리는 20건 모두 감소했다. 다만 **재배치 자체와 순위 매칭의 효과가 다르다.** 매칭이 작동하는 깊이 2–5에서 첫 유효 후보 대비 원본과의 평균 순위 거리는 0.136에서 0.064로 16건 모두 줄었지만, 외부 정상 대비 이전 점수 AUROC가 낮아진 경우는 8/16건이다. 바뀐 정점 수의 단계별 중앙값을 평균하면 10.41개에서 4.28개로 줄었다. 매칭이 작은 변화를 선호할 가능성이 있다.

## 2. 전체 재학습 결과

[기존 MCMC](../prefix_quantile_20261218/results.md)의 데이터 분할, 시드, 전처리, GIN, 6개 head, 단계별 40 epoch, 보정 방식과 합성 점수를 유지했다. [첫 유효 후보](random.yaml)와 [순위 매칭](../../configs/generation/prefix_recombination.yaml)을 각각 4회 처음부터 학습했다. 두 방식은 깊이 0과 1의 생성 표본과 학습한 가중치가 정확히 일치했다. 깊이 2부터는 각 모델이 생성한 대조군에 따라 뒤쪽 가중치와 경계도 달라진다. 실행은 `agdiff` 환경의 CPU에서 진행했다.

| 실제 test AUROC | 기존 MCMC | 첫 유효 후보 | 순위 매칭 |
|---|---:|---:|---:|
| ENZYMES seed 0 | 63.42% | 52.26% | 41.94% |
| ENZYMES seed 1 | 70.36% | 66.56% | 54.16% |
| ENZYMES seed 2 | 56.72% | 62.46% | 69.02% |
| **ENZYMES 평균 ± 표본 표준편차** | **63.50 ± 6.82%** | **60.43 ± 7.36%** | **55.04 ± 13.56%** |
| **BZR seed 0** | **71.07%** | **64.34%** | **61.63%** |

![깊이를 하나씩 추가한 합성 점수의 실제 이상 탐지 AUROC](test_depth.png)

[깊이별 측정치](test_depth.csv)는 저장된 test 예측에서 계산한 사후 진단이다. 모든 본 비교는 원래 정한 $S_5$로 했다.

- **ENZYMES**에서 새 두 모델의 $S_0$ 평균 AUROC는 41.00%다. 깊이 1까지 합치면 53.93%로 회복하지만, 매칭 모델은 이후 네 head를 더해도 55.04%에 그쳤다.
- **BZR**은 두 재배치 모델의 $S_0$가 78.79%였다. 매칭 모델은 각 head를 합칠 때마다 AUROC가 낮아져 61.63%로 끝났다. 깊이 1–5의 개별 head AUROC도 45.24–53.52%였다. 구조를 고정한 대조군에 추가 층이 반응해도 실제 이상에 대한 순위 신호는 약했다.

마지막 내부 보정 경계 $S_5>\tau_5$를 적용한 결과다. ENZYMES는 3개 seed 평균이다.

| 데이터 | 생성기 | AP | 오탐률 | 탐지율 |
|---|---|---:|---:|---:|
| ENZYMES | 기존 MCMC | 98.75% | 6.67% | 19.73% |
| ENZYMES | 첫 유효 후보 | 98.78% | 16.67% | 31.13% |
| ENZYMES | 순위 매칭 | 98.34% | 33.33% | 31.40% |
| BZR | 기존 MCMC | 88.03% | 0.00% | 18.60% |
| BZR | 첫 유효 후보 | 85.71% | 9.09% | 36.05% |
| BZR | 순위 매칭 | 84.04% | 9.09% | 32.56% |

새 방식은 탐지율과 오탐률이 함께 올랐다. ENZYMES test는 정상 10개와 이상 500개이므로 정상 한 개에 따라 오탐률이 10%p씩 움직이고, 이상 비율만으로도 AP의 기준이 98.04%다. BZR은 정상 33개와 이상 86개이며 한 seed의 결과다. [순위 매칭 평가](match_test.csv)와 [첫 유효 후보 평가](random_test.csv)에 개별 지표를 저장했다.

## 3. 쉬운 단서와 다음 층의 학습 신호

BZR 깊이 2의 기존 학습용 대조군은 256개 전부 비연결이었고 두 새 방식은 모두 0개였다. ENZYMES 깊이 5에서 fit의 속성별 범위를 벗어난 정점의 비율은 기존 평균 45.5%에서 모두 0%가 됐다. 두 지표는 생성기 설계로 직접 통제한 성질이다. 속성 조합의 물리적 타당성까지 확인한 것은 아니다.

| 재학습한 뒤의 평균 진단 | 기존 MCMC | 첫 유효 후보 | 순위 매칭 |
|---|---:|---:|---:|
| 이전 점수 방향 보정 AUROC, 깊이 1–5 | 0.943 | 0.612 | 0.615 |
| 이전 점수 KS 거리, 깊이 1–5 | 0.855 | 0.314 | 0.352 |
| 현재 head AUROC, 깊이 2–5 | 0.920 | 0.559 | 0.463 |
| 현재 head 방향 보정 AUROC, 깊이 2–5 | 0.920 | 0.627 | 0.610 |

현재 head는 경계를 통과한 validation 정상과 별도 평가 대조군을 비교했다. 모델에 따라 통과한 정상 집합도 달라지므로 1절의 고정 모델 비교와 구분한다. 방향 보정 결과를 보면 매칭 모델에서 일부 층은 생성 표본을 정상보다 낮게 평가했다.

각 대조군을 **자신의 원본**과 직접 비교해도 차이가 있었다. 깊이 2–5의 평가용 대조군 2,048개 중 현재 head 점수가 원본보다 상승한 표본은 첫 유효 후보 1,789개(87.4%), 순위 매칭 1,518개(74.1%)였다. 원본은 fit 정상으로 이미 학습에 쓰였고, 평가용 재배치 원본만 학습용 재배치 원본과 분리했다. 이 비율은 미관측 정상에 대한 일반화 성능으로 해석할 수 없다.

BZR에서는 재배치 여지도 좁았다. 매칭 모델의 깊이 2–5 학습용 제안 중 모멘트가 바뀌고 경계를 통과한 비율은 단계별 2.07–2.91%였다. 저장 표본의 변경 정점 수 중앙값은 매 단계 2개였다. ENZYMES에서는 같은 비율이 34.58–85.25%였다. 같은 원본을 반복 사용하므로 고유한 표본 수만큼 독립적인 관측이 생기지는 않는다.

**결론.** 이전 점수로 쉽게 구분되는 문제는 완화했지만 관측된 구조를 그대로 재사용하면 순수한 구조 이상을 직접 대조할 수 없다. 이번 결과로는 순위 매칭 모델을 기존 이상 탐지기의 성능 개선판으로 추천하기 어렵다. 다음 검증에서는 같은 정점 변경 수 안에서 후보를 비교해, 매칭 자체의 효과와 원본에 가한 변화의 크기를 분리할 필요가 있다.

## 4. 검증 및 재현

- 두 재배치 모델군을 합해 **48개 단계, 96개 checkpoint, 저장 표본 18,432개**를 전수 검사했다. 모든 표본이 원본 인접행렬과 깊이별 속성 보존 조건을 지켰다. 원본과 같은 fit 그래프, 한 묶음 내 중복, 원본 좌표로 내보낸 뒤 재표준화했을 때 경계 판정 반전은 모두 0건이었다. 이전 head와 보정값의 고정, 다음 경계 재계산도 확인했다. [매칭 검사](match_audit.json) · [첫 후보 검사](random_audit.json)
- [표본 통계](match_diagnostics.csv) · [첫 후보 통계](random_diagnostics.csv) · [기존 통계](previous_diagnostics.csv) · [단계별 생성 지표](generation/stage_metrics.csv) · [ENZYMES 그림](generation/enzymes_recombination.png) · [BZR 그림](generation/bzr_recombination.png)
- [매칭의 점수별 진단](match_separation.csv) · [첫 후보 진단](random_separation.csv) · [기존 진단](previous_separation.csv) · [학습 결과와 예측 원본](../../outputs/prefix_conditional/recombination_20261218/)

[제안서의 명령](../../docs/gin_prefix_recombination.md#실행)으로 기본 모델을 실행한다. 첫 후보 비교에는 `--config reports/prefix_recombination_20261218/random.yaml`을 지정하고 출력 경로에 `_random`을 붙인다. 학습과 test 평가는 새 경로를 지정해야 한다. 기존 출력의 재검사는 다음 명령으로 실행할 수 있다.

```bash
py=/home/mingeon/.conda/envs/agdiff/bin/python
out=outputs/prefix_conditional/recombination_20261218
old=outputs/prefix_conditional/q95_20261218
rep=reports/prefix_recombination_20261218
"$py" scripts/diagnose_prefix_separation.py --frozen-comparison --runs "$old/enzymes" "$old/bzr" --output "$rep/frozen_comparison.csv"
"$py" scripts/diagnose_prefix_separation.py --runs "$out/enzymes" "$out/bzr" --output "$rep/match_separation.csv"
"$py" scripts/diagnose_prefix_graphs.py --runs "$out/enzymes" "$out/bzr" --output "$rep/match_diagnostics.csv"
"$py" scripts/audit_prefix_recombination.py --runs "$out/enzymes" "$out/bzr" --output "$rep/match_audit.json"
python scripts/summarize_prefix_conditional.py --runs "$out"/{enzymes,bzr,enzymes_random,bzr_random} --output "$rep/generation"
python "$rep/plot_depth.py"
```

마지막 두 명령은 Matplotlib과 scikit-learn을 설치한 기본 Anaconda 환경에서 실행했다.
