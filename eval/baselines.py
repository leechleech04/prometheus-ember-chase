"""학습하지 않은 기준선 독수리 3종: 무작위, 단순 추격, 봉화대 지키기.

실행: python -m eval.baselines   -> results/baselines.csv
"""
import csv
from pathlib import Path

import numpy as np

from env.grid import MOVES, Grid, load_config, manhattan
from eval.evaluate import METRICS, evaluate_final


def random_policy(grid, seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs, info: int(rng.integers(len(MOVES)))


def chase_policy(grid):
    """주인공의 현재 칸에 가장 가까워지는 행동. 같으면 번호가 작은 행동."""
    def policy(obs, info):
        nexts, player = grid.eagle_next[info["eagle_xy"]], info["player_xy"]
        return min(range(len(MOVES)), key=lambda a: manhattan(nexts[a], player))
    return policy


def guard_policy(grid):
    """주인공과 더 가까운 봉화대로 가서 버틴다. 거리가 같으면 독수리와 가까운 쪽."""
    def policy(obs, info):
        eagle, player = info["eagle_xy"], info["player_xy"]
        i = min(range(len(grid.beacons)),
                key=lambda j: (manhattan(grid.beacons[j], player), grid.eagle_dist[j][eagle]))
        nexts = grid.eagle_next[eagle]
        return min(range(len(MOVES)), key=lambda a: grid.eagle_dist[i][nexts[a]])
    return policy


BASELINES = {"random": random_policy, "chase": chase_policy, "guard": guard_policy}


def run_baselines(config_path=None):
    grid = Grid(load_config(config_path))
    return {name: evaluate_final(make(grid), config_path) for name, make in BASELINES.items()}


def mean_prevent(finals):
    return sum(m["prevent_rate"] for m in finals) / len(finals)


def print_table(results):
    print(f"{'':<12}{'A':>8}{'B':>8}{'C':>8}{'mean':>8}{'timeout':>9}")
    for name, finals in results.items():
        cells = "".join(f"{m['prevent_rate']:>8.1%}" for m in finals)
        timeout = sum(m["timeout_rate"] for m in finals) / len(finals)
        print(f"{name:<12}{cells}{mean_prevent(finals):>8.1%}{timeout:>9.1%}")


def main():
    results = run_baselines()
    print_table(results)
    path = Path("results/baselines.csv")
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ("baseline", *METRICS, "stand_in"), lineterminator="\n")
        writer.writeheader()
        for name, finals in results.items():
            for m in finals:
                writer.writerow({"baseline": name, **{k: round(v, 5) if isinstance(v, float) else v
                                                      for k, v in m.items()}})
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
