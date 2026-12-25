# 불씨 쟁탈전 (prometheus-ember-chase)

독수리 한 마리가 불씨를 나르는 대역 주인공을 쫓는 11×11 격자 환경이다. 채린(DQN), 나경(PPO), 도현(Q러닝)이 같은 조건으로 학습시키고, 1/3 회의에서 알고리즘 하나를 고른다.

**규칙과 기준은 이 README로 통일한다.** 노션 가이드와 다른 내용이 있으면 이 문서를 따른다.

## 지금 할 일

1. 깃허브 초대를 수락하고, 아래 "설치"대로 설치한 뒤 `python -m pytest`가 통과하는지 확인한다.
2. `algos/`의 자기 폴더에 학습 코드를 넣고 짧게 돌려 `log.csv`, `final.csv`, 체크포인트가 생기는지 확인한다.
3. 12/27 정오에 `v0.1` 태그가 나오면 새로 받아서 조정과 최종 학습을 시작한다.

| 날짜 | 할 일 | 끝났다는 기준 |
| --- | --- | --- |
| ~12/26 | 설치, 학습 코드 작성, 짧은 시험 학습 | 자기 결과 폴더에 파일 세 종류가 생긴다 |
| 12/27 정오 | `v0.1` 받기: `git fetch --tags` 후 `git merge v0.1` | `python -m pytest` 통과 |
| 12/27~12/28 | 하이퍼파라미터 조정. 시드 100, 101만 쓴다 | 최종 설정을 `tuning.md`에 적었다 |
| 12/29~1/1 | 시드 0, 1, 2로 최종 학습. 설정을 바꾸지 않는다 | 세 시드의 `log.csv`, `final.csv`가 있다 |
| 1/2 | 결과를 저장소에 올린다 | `python -m eval.compare`에 자기 결과가 나온다 |
| 1/3 | 대면 회의. 자기 알고리즘을 3분 안에 설명한다 | |

## 노션 가이드에서 바뀐 것

| 항목 | 노션 | 지금 | 이유 |
| --- | --- | --- | --- |
| 봉화대 | 1곳 | (10, 4)와 (4, 10) 2곳. 한 곳에만 도착해도 배달 | 1곳이면 독수리가 그 위에 서 있기만 해도 100% 막아서 비교가 안 된다 |
| 대역 C의 목표 | 봉화대 하나 | 매 틱 더 유리한 봉화대로 바꾼다 | 봉화대가 2곳이 되었다 |
| 최단 경로가 여러 개일 때 | 정하지 않음 | 무작위로 고른다 | 독수리가 경로 하나만 외우는 것을 막는다 |
| 승자 기준 | 저지율 다음에 학습 속도 | 저지율 다음에 **포획률** | 잡지 않고 시간만 끌어도 저지율이 높게 나온다 |
| 더미 환경 | 먼저 배포 | 없음 | 진짜 환경이 바로 나왔다 |

포획과 배달이 같은 틱에 일어나면 포획이 우선하고, 시간 초과에는 추가 보상이 없다. 대역 값(멈칫 10%, 흔들림 20%, 조심 거리 3)도 노션 그대로 확정한다.

## 설치

파이썬 3.11 이상이 필요하다. 모든 명령은 저장소 최상위 폴더에서 실행한다.

```bash
git clone https://github.com/leechleech04/prometheus-ember-chase.git
cd prometheus-ember-chase
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

## 환경 쓰기

```python
from env.ember_chase_env import EmberChaseEnv

env = EmberChaseEnv()
obs, info = env.reset(seed=0)                              # 대역은 무작위
obs, info = env.reset(seed=0, options={"stand_in": "A"})   # 대역 지정
obs, reward, terminated, truncated, info = env.step(4)
```

| 항목 | 내용 |
| --- | --- |
| 관측 | (6, 11, 11) float32. 채널은 바위, 기둥, 봉화대, 독수리, 주인공, 남은 시간. 배열은 `obs[채널, y, x]` 순서 |
| 726차원 벡터 | `flatten_obs(obs)` |
| Q러닝용 상태 | `tabular_state(info)` → (독수리 x, 독수리 y, 주인공 x, 주인공 y, 시간 구간). Q 표 크기는 `SHAPE + (5,)` |
| 행동 | 0 위, 1 아래, 2 왼쪽, 3 오른쪽, 4 제자리 |
| 보상 | 포획 +10, 배달 -10, 매 틱 -0.01, 시간 초과는 추가 없음 |
| 종료 | 포획, 배달, 65틱 경과. 모두 `terminated=True`이고 `truncated`는 늘 `False` |
| `info` | `outcome`, `eagle_xy`, `player_xy`, `ticks_left`, `stand_in` |

**학습 중에는 처음 한 번만 seed를 넣고, 그다음부터는 `env.reset()`을 seed 없이 부른다.** 매번 같은 seed를 넣으면 같은 에피소드만 반복된다.

`stand_in`은 기록용이라 정책이 행동을 고르는 데 쓰면 안 된다. 평가 함수는 이 값을 정책에 넘기지 않는다.

## 규칙

![맵](docs/map.png)

- 한 틱에 주인공과 독수리가 같은 시작 상태를 보고 동시에 한 칸 움직인다.
- 바위는 주인공만 막고, 기둥은 둘 다 막는다.
- 같은 칸에 도착하거나 자리를 맞바꾸면 포획이다. 봉화대에 동시에 도착해도 포획이 우선한다.
- 봉화대 두 곳 중 어디든 도착하면 배달이다.

| 대역 | 움직임 |
| --- | --- |
| A 최단경로형 | 처음에 봉화대 하나를 무작위로 정하고 최단 경로로 간다 |
| B 흔들리는형 | A와 같지만 20% 확률로 무작위 방향으로 간다 |
| C 조심형 | 매 틱 더 유리한 봉화대를 고르고, 독수리가 거리 3 이내면 멀어진다 |

셋 다 10% 확률로 제자리에 선다. 모든 값은 `config.yaml`에 있다.

## 담당별 가이드

노션에 있는 세 사람의 코드 뼈대는 이 환경에서 끝까지 돌아가는 것을 확인했다. 그 코드와 시작값에서 출발하면 된다. 뼈대에 빠진 두 가지만 직접 넣는다.

**출력 폴더 만들기** (셋 다, 코드 시작 부분)

```python
import os
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)
```

**중간 체크포인트 저장** (DQN, PPO의 `EvalCallback`. `"dqn"`은 자기 알고리즘 이름으로 바꾼다)

```python
# __init__ 안에
self.save_at = [int(BUDGET * f) for f in (0.10, 0.25, 0.50)]

# _on_step 맨 앞에
if self.save_at and self.num_timesteps >= self.save_at[0]:
    self.model.save(f"{OUT}/checkpoints/dqn_seed{SEED}_step{self.save_at.pop(0)}")
```

### 채린: DQN (`algos/dqn/`)

- 조정 순서: `learning_rate` → `exploration_fraction` → `target_update_interval`. 한 번에 하나씩 바꾼다.
- 참고 결과에서는 학습 후반에도 저지율이 87~93% 사이에서 흔들렸다.
- C를 잡지 않고 시간만 끄는 경향이 있었다. `final.csv`에서 C의 `catch_rate`를 꼭 본다.

### 나경: PPO (`algos/ppo/`)

- 조정 순서: `learning_rate` → `ent_coef` → `n_epochs`.
- 환경 8개를 묶으면 `num_timesteps`가 이미 모든 환경의 스텝을 합친 수다. 따로 곱하지 않는다.
- C를 거의 잡지 못하고 시간만 끌었다. `final.csv`에서 C의 `catch_rate`를 꼭 본다.

### 도현: Q러닝 (`algos/qlearning/`)

- 상태는 `env/tabular.py`의 `tabular_state(info)`, Q 표 크기는 `SHAPE + (5,)`다.
- 조정 대상: 학습률, 탐험을 줄이는 기간(`EPS_FRAC`), 시간 구간을 뺀 상태.
- 중간 체크포인트는 10%, 25%, 50% 시점에 `np.save`로 저장한다.
- `eval/freeze_check.py`의 Q러닝은 환경 점검용이다. 비교 실험은 직접 짠 코드로 한다.

### 참고 결과

노션의 시작값 그대로 100만 스텝, 시드 100으로 **한 번씩만** 돌린 결과다. 비교 실험 결과가 아니므로 순위로 읽지 않는다.

| 알고리즘 | 평균 저지율 | 평균 포획률 | C 저지율 | C 포획률 | 걸린 시간 |
| --- | --- | --- | --- | --- | --- |
| DQN | 89% | 64% | 82% | 7% | 약 22분 |
| PPO | 87% | 64% | 69% | 0.3% | 약 14분 |
| Q러닝 | 86% | 85% | 69% | 67% | 약 11초 |

DQN과 PPO는 CPU 2개짜리 서버에서 동시에 돌린 시간이다.

## 평가와 기록

`policy_fn(obs, info)`만 만들어 공통 함수에 넘긴다. 평가 때는 탐험을 끄고 가장 좋은 행동만 고른다. Stable-Baselines3는 `deterministic=True`를 쓴다.

| 종류 | 언제 | 부르는 방법 |
| --- | --- | --- |
| 주기 평가 | 예산의 1/50마다 | `evaluate(policy_fn, 100, 10000)` 또는 `evaluate_periodic(policy_fn)` |
| 최종 평가 | 학습이 끝난 뒤 한 번 | `evaluate_final(policy_fn)`. 대역마다 300판 |

저장은 노션 뼈대처럼 pandas로 해도 되고, 아래 함수를 써도 된다.

```python
from eval.evaluate import append_log, evaluate_final, evaluate_periodic, write_final

append_log("ppo", seed, steps, evaluate_periodic(policy_fn), elapsed_sec)
write_final("ppo", seed, steps, evaluate_final(policy_fn), elapsed_sec)
```

`append_log`는 기존 파일에 이어 쓴다. 같은 시드를 다시 돌릴 때는 `log.csv`를 먼저 지운다.

### 1/2까지 올릴 것

```
results/<qlearning|dqn|ppo>/seed<0|1|2>/
  log.csv
  final.csv
  checkpoints/<알고리즘>_seed<번호>_step<스텝>    예산의 10%, 25%, 50%, 100%
algos/<알고리즘>/
  학습 코드
  tuning.md    최종 설정, 조정하면서 바꾼 값과 결과, 이상했던 점 한 줄
```

조정용 시드 100, 101의 결과는 `results/`에 올리지 않는다. 비교표가 최종 시드와 섞어 계산한다.

## 꼭 지킬 규칙

- 학습량은 알고리즘마다 **100만 스텝**이다. 평가에 쓴 스텝은 세지 않는다.
- 최종 시드 0, 1, 2의 결과를 모두 올린다. 좋은 시드만 고르지 않는다.
- 최종 평가에는 **마지막 스텝의 모델**을 쓴다. 할인율은 셋 다 0.99다.
- 12/29부터는 설정을 바꾸지 않는다. 중간에 망가지면 원인을 고친 뒤 세 시드를 처음부터 다시 돌린다.
- GPU를 쓰지 않는다. PyTorch는 `torch.set_num_threads(1)`을 넣고, 쓴 컴퓨터 사양을 `tuning.md`에 적는다.
- 코드는 `algos/`의 자기 폴더에만 넣는다. `env/`, `eval/`, `config.yaml`은 고치지 않는다.
- 환경 버그가 의심되면 직접 고치지 말고 찬형에게 재현 코드를 보낸다.

## 승자 기준

위에서부터 차례로 적용하고, 앞 기준에서 갈리면 거기서 끝낸다. 결과를 본 뒤에는 바꾸지 않는다.

| 순서 | 기준 | 방법 |
| --- | --- | --- |
| 1 | 배달 저지율 | 시드 3개의 최종 평가 평균. 차이가 3%p 이상이면 높은 쪽 |
| 2 | 포획률 | 같은 방법으로 평균. 차이가 3%p 이상이면 높은 쪽 |
| 3 | 학습 속도 | 가장 높은 최종 저지율의 90%에 처음 도달한 스텝이 적은 쪽 |
| 4 | 시드 간 편차 | 최종 저지율의 표준편차가 작은 쪽 |
| 5 | 학습 시간과 웹 연결 | 걸린 시간과 웹에 넣는 난이도 |

셋 다 저지율이 95% 이상이면 2번부터 본다. 시드 간 편차가 알고리즘 간 차이보다 크면 우연일 수 있다고 함께 기록한다. 수치는 `python -m eval.compare`가 계산한다.

## 막혔을 때

| 증상 | 먼저 볼 것 |
| --- | --- |
| 저지율이 계속 7% 근처다 | 무작위 독수리와 같은 수준이다. 평가 함수에 학습한 정책을 넘겼는지, 탐험이 꺼져 있는지 본다 |
| 저지율이 66%를 못 넘는다 | 단순 추격보다 못한 상태다. 곡선이 아직 오르는 중인지 본다 |
| C의 저지율은 높은데 포획률이 낮다 | 잡지 않고 시간만 끄는 정책이다. 조정할 때 포획률도 함께 본다 |
| 같은 에피소드만 반복된다 | `reset`에 매번 같은 seed를 넣고 있지 않은지 본다 |
| `No module named 'env'` | 최상위 폴더에서 `python -m algos.dqn.train`처럼 실행한다 |

해결이 안 되면 하루를 넘기기 전에 단체방에 올린다.

## 기준선과 속도

최종 평가와 같은 조건(대역마다 300판, seed 20000~20299)으로 잰 배달 저지율이다.

| 독수리 | A | B | C | 평균 |
| --- | --- | --- | --- | --- |
| 무작위 | 9.7% | 12.0% | 0.3% | 7.3% |
| 단순 추격 | 72.7% | 84.7% | 39.7% | 65.7% |
| 봉화대 지키기 | 57.7% | 70.0% | 9.0% | 45.6% |
| 점검용 Q러닝 100만 스텝, seed 100 | 98.0% | 96.0% | 77.7% | 90.6% |
| 점검용 Q러닝 100만 스텝, seed 101 | 98.0% | 95.7% | 81.7% | 91.8% |

점검용 Q러닝은 환경이 학습 가능한지 보려고 돌린 것이며 비교 실험 결과가 아니다.

무작위 행동 기준 환경 속도는 초당 약 26만 스텝이다. Intel Xeon 2.30GHz 클라우드 서버, Linux, Python 3.11.18에서 한 프로세스로 쟀다.

## 명령 모음

| 명령 | 하는 일 |
| --- | --- |
| `python -m pytest` | 단위 테스트 |
| `python -m eval.baselines` | 기준선 3종을 재서 `results/baselines.csv`에 저장 |
| `python -m eval.freeze_check` | 속도, 기준선, 점검용 Q러닝으로 동결 조건 확인 |
| `python -m eval.compare` | 비교표와 학습 곡선을 `results/summary/`에 저장 |
| `python -m env.draw_map` | 맵 그림을 다시 그림 |
