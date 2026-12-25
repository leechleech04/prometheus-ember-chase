"""공통 평가 함수. 세 알고리즘 모두 이 파일로만 평가한다.

정책은 policy_fn(obs, info) -> 행동 번호(0~4) 모양의 함수다.
info에는 eagle_xy, player_xy, ticks_left만 넘긴다. 대역 종류는 정책이 볼 수 없다.
"""
import csv
from pathlib import Path

from env.ember_chase_env import EmberChaseEnv
from env.stand_ins import STAND_INS

METRICS = ("prevent_rate", "catch_rate", "delivered_rate", "timeout_rate",
           "mean_reward", "mean_len")
LOG_COLUMNS = ("algorithm", "seed", "steps", *METRICS, "elapsed_sec")
FINAL_COLUMNS = (*LOG_COLUMNS, "stand_in")
POLICY_INFO = ("eagle_xy", "player_xy", "ticks_left")


def evaluate(policy_fn, n_episodes, seed_base, stand_in=None, config_path=None):
    """seed_base부터 n_episodes판을 돌린다. stand_in이 None이면 A, B, C를 번갈아 쓴다."""
    env = EmberChaseEnv(config_path)
    counts = {"catch": 0, "delivered": 0, "timeout": 0}
    total_reward = total_len = 0
    for i in range(n_episodes):
        kind = stand_in or STAND_INS[i % len(STAND_INS)]
        obs, info = env.reset(seed=seed_base + i, options={"stand_in": kind})
        done = False
        while not done:
            action = policy_fn(obs, {k: info[k] for k in POLICY_INFO})
            obs, reward, done, _, info = env.step(action)
            total_reward += reward
            total_len += 1
        counts[info["outcome"]] += 1
    n = n_episodes
    return {
        "prevent_rate": (counts["catch"] + counts["timeout"]) / n,
        "catch_rate": counts["catch"] / n,
        "delivered_rate": counts["delivered"] / n,
        "timeout_rate": counts["timeout"] / n,
        "mean_reward": total_reward / n,
        "mean_len": total_len / n,
    }


def evaluate_periodic(policy_fn, config_path=None):
    """주기 평가: 100판, seed 10000~10099, 대역 번갈아."""
    cfg = EmberChaseEnv(config_path).config["eval"]
    return evaluate(policy_fn, cfg["periodic_episodes"], cfg["periodic_seed"],
                    config_path=config_path)


def evaluate_final(policy_fn, config_path=None):
    """최종 평가: 대역마다 300판, seed 20000~20299. 대역별 딕셔너리 3개를 돌려준다."""
    cfg = EmberChaseEnv(config_path).config["eval"]
    return [
        {**evaluate(policy_fn, cfg["final_episodes_per_stand_in"], cfg["final_seed"],
                    kind, config_path), "stand_in": kind}
        for kind in STAND_INS
    ]


def run_dir(algorithm, seed, results_dir="results"):
    return Path(results_dir) / algorithm / f"seed{seed}"


def _write(path, columns, rows, append):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not append or not path.exists()
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        if new:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 5) if isinstance(v, float) else v
                             for k, v in row.items()})


def append_log(algorithm, seed, steps, metrics, elapsed_sec, results_dir="results"):
    """주기 평가 한 번을 log.csv에 한 줄 덧붙인다."""
    row = {"algorithm": algorithm, "seed": seed, "steps": steps, **metrics,
           "elapsed_sec": float(elapsed_sec)}
    _write(run_dir(algorithm, seed, results_dir) / "log.csv", LOG_COLUMNS, [row], True)


def write_final(algorithm, seed, steps, finals, elapsed_sec, results_dir="results"):
    """evaluate_final의 결과를 final.csv에 대역별로 한 줄씩 쓴다. 다시 부르면 덮어쓴다."""
    rows = [{"algorithm": algorithm, "seed": seed, "steps": steps, **m,
             "elapsed_sec": float(elapsed_sec)} for m in finals]
    _write(run_dir(algorithm, seed, results_dir) / "final.csv", FINAL_COLUMNS, rows, False)
