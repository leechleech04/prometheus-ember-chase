# 불씨 쟁탈전 (prometheus-ember-chase)

독수리 한 마리가 불씨를 나르는 대역 주인공을 쫓는 11×11 격자 환경이다. Q러닝, DQN, PPO를 같은 조건에서 비교하려고 만들었다.

> **상태: 동결 전.** 맵과 규칙은 팀 확인을 기다리는 제안값이다. `v0.1` 태그가 붙기 전까지는 바뀔 수 있으니, 최종 학습은 태그가 붙은 뒤에 시작한다.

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

## 학습하면서 평가하고 기록하기

알고리즘 담당은 `policy_fn(obs, info)`만 만들면 된다. 평가 때는 탐험을 끄고 가장 좋은 행동만 고른다.

```python
from eval.evaluate import append_log, evaluate_final, evaluate_periodic, write_final

def policy_fn(obs, info):                      # Stable-Baselines3 예시
    return int(model.predict(obs, deterministic=True)[0])

# 예산의 1/50마다
append_log("ppo", seed, steps, evaluate_periodic(policy_fn), elapsed_sec)

# 학습이 끝난 뒤 마지막 스텝의 모델로 한 번
write_final("ppo", seed, steps, evaluate_final(policy_fn), elapsed_sec)
```

- 알고리즘 이름은 `qlearning`, `dqn`, `ppo` 중 하나다.
- 결과는 `results/<알고리즘>/seed<번호>/`의 `log.csv`와 `final.csv`에 쌓인다. 같은 시드를 다시 돌릴 때는 기존 `log.csv`를 먼저 지운다.
- 모델은 예산의 10%, 25%, 50%, 100%에 `checkpoints/<알고리즘>_seed<번호>_step<스텝>`으로 저장한다.

## 공통 규칙

- 모두 `v0.1` 태그와 같은 `config.yaml`을 쓴다. 코드는 `algos/`의 자기 폴더에만 넣는다.
- 최종 시드는 0, 1, 2, 조정용 시드는 100, 101이다.
- 학습량은 환경 스텝 수로 맞춘다. 병렬 환경은 모든 환경의 스텝을 합산하고, 평가에 쓴 스텝은 세지 않는다.
- GPU를 쓰지 않고 `torch.set_num_threads(1)`을 넣는다.
- 환경 버그가 의심되면 직접 고치지 말고 찬형에게 재현 코드를 보낸다.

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
