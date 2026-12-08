# Recommender System Project

**2026713004 · Minseok Jeong**

[SKKU Recommender System Challenge](https://www.kaggle.com/competitions/skku-esw-4024-recommender-system)의 제출 모델 코드와 설정을 관리하는 저장소입니다. 대회 제공 MovieLens 가공 데이터로 사용자별 영화 20개를 추천합니다. 프로젝트 제출 v3–v107의 구현을 포함합니다.

## 보고 모델: v99

Public 최고 모델은 **평점 가중 MLP 스태킹 모델**입니다.

1. EASE·SLIM·UserKNN·Markov·SASRec 계열의 6개 점수에서 Top-100을 모아 후보를 생성합니다.
2. 모델 점수, 사용자·영화 통계, 유사도와 순서 정보 등 후보별 138개 특징을 구성합니다.
3. 후보 맥락의 평균·최댓값을 활용하는 MLP로 재정렬하고, 내부 8개 멤버의 점수를 평균해 Top-20을 출력합니다.

학습에는 `(rating / 5)^4`를 가중치로 사용하는 listwise cross-entropy를 적용했습니다. 최종 재정렬기는 attention 없는 MLP이며, 앞단 SASRec에는 self-attention이 사용됩니다. v99는 기존 v24 구성 모델의 전체학습 가중치를 재사용한 제출입니다.

| 모델 | Local NDCG@20 | Public NDCG@20 | Private NDCG@20 |
|---|---:|---:|---:|
| v99 | 0.219495 | **0.20662** | 0.20001 |

로컬 검증은 사용자별 시간순 약 80:20 분할(64,246 / 16,375건)을 사용했습니다. 평점 4 이상을 정답으로 평가하며, 정답이 있는 593명의 NDCG@20을 평균했습니다. 추천에서는 학습에 이미 등장한 영화를 제외합니다. Public 최고를 기준으로 보고 모델을 선택했으며, 로컬 평균 방식까지 Kaggle 구현과 동일하다고 확인한 것은 아닙니다.

## 코드 위치

| 경로 | 내용 |
|---|---|
| [submission/rs_project](submission/rs_project) | 제출 모델 및 공통 처리 코드 |
| [submission/configs](submission/configs) | 제출별 설정 |
| [submission/configs/v99.json](submission/configs/v99.json) | v99 설정과 체크포인트 해시 |
| [submission/rs_project/query_tabular.py](submission/rs_project/query_tabular.py) | 최종 MLP 구조 |
| [submission/rs_project/rating4_standalone.py](submission/rs_project/rating4_standalone.py) | v99 추론·CSV 생성 경로 |
| [submission/scripts](submission/scripts), [submission/slurm](submission/slurm) | 실행 스크립트 |
| [submission/requirements.txt](submission/requirements.txt) | 기본 의존성 |

## 실행 안내

실험은 Slurm GPU 계산 노드에서 수행했습니다. v99 실행 진입점은 [run_rating4_standalone.sh](submission/scripts/run_rating4_standalone.sh)이며, 설정 파일·전처리된 전체 이력 파일·새 출력 디렉터리를 인자로 받습니다.

v99 실행에는 설정에 기록된 데이터, 전처리 특징과 저장 체크포인트가 필요합니다. 해당 산출물은 서버에 별도 보관되어 있으므로 저장소를 복제하는 것만으로 바로 실행되지는 않습니다. 제출 당시 저장 체크포인트 재추론과 CSV 일치, 사용자 588명별 20개 추천·중복·기관측 제외 검사를 수행했습니다.

데이터·학습 가중치·탐색 결과·보고서는 이 저장소에 포함하지 않습니다. 제출별 구현 변경은 커밋 이력에서 확인할 수 있습니다.
