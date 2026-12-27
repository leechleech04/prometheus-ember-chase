# Q러닝

Q러닝 담당은 이 폴더에만 코드를 넣는다. 공통 규칙은 저장소 최상위 README를 본다.

## 실행

저장소 최상위 폴더에서 실행한다. Python 3.11 이상을 사용한다.

```bash
python -m pytest
python -m pytest algos/qlearning/test_train.py
python -m algos.qlearning.train --seed 100 --steps 100000
```

기본 설정은 실험 가이드의 시작값이다: ALPHA=0.1, GAMMA=0.99, EPS_START=1.0,
EPS_END=0.05, EPS_FRAC=0.5, 시간 구간 사용. Q 표는 float32다.

조정용 실행의 예시는 다음과 같다. 실제 조정은 100만 스텝 동일 예산에서 시드 100, 101을 사용한다.
한 번에 하나의 설정만 바꾼다. 아직 최종 설정은 확정하지 않았다.

```bash
python -m algos.qlearning.train --seed 100 --steps 1000000 --alpha 0.2
python -m algos.qlearning.train --seed 101 --steps 1000000 --eps-frac 0.75
python -m algos.qlearning.train --seed 100 --steps 1000000 --no-time-bin
```

시드 100/101의 결과는 기본적으로 이 폴더의 Git 제외 대상인 `local_results/` 아래 설정별 폴더에
저장한다. 동일 설정 및 시드의 파일이 이미 있으면 덮어쓰지 않고 오류를 낸다.
다시 실행하려면 이전 실행 폴더를 이동하거나 별도의 `--results-dir`를 지정한다.
조정 결과를 공통 `results/`에 넣지 않는다.

최종 학습은 설정을 확정한 다음에만 시드 0, 1, 2에 같은 설정으로 각 100만 스텝 진행한다.
이 시드들은 100만 스텝 이외의 실행을 거부하며 기본 출력 위치는 공통 `results/qlearning/`이다.

## 출력

- `log.csv`: 공통 주기 평가 결과 (100만 스텝 기준 2만 스텝마다 1회)
- `final.csv`: A/B/C 각 300판 평가 결과
- `checkpoints/qlearning_seed{seed}_step{steps}.npy`: 예산의 10%, 25%, 50%, 100% Q 표

평가는 탐험 없는 greedy argmax로 진행하고, 학습 스텝과 평가 스텝은 별도로 처리한다.
실행 시간은 학습 루프만 잰 시간과 평가 및 저장을 포함한 총 시간을 함께 출력한다.
