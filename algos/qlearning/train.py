"""Tabular Q-learning for the frozen EmberChaseEnv comparison.

Run from the repository root: python -m algos.qlearning.train --help
"""
import argparse
import time
from pathlib import Path

import numpy as np

from env.ember_chase_env import EmberChaseEnv
from env.tabular import SHAPE, tabular_state
from eval.evaluate import append_log, evaluate_final, evaluate_periodic, run_dir, write_final

# hyperparameter
ALGORITHM = "qlearning"
BUDGET = 1_000_000
ALPHA, GAMMA = 0.1, 0.99
EPS_START, EPS_END, EPS_FRAC = 1.0, 0.05, 0.5
ACTION_COUNT = 5
LOCAL_RESULTS = Path(__file__).resolve().parent / "local_results"


# state 정의 및 Q-table 생성
def state_from_info(info, use_time=True):
    state = tabular_state(info)
    return state if use_time else state[:-1]


def make_q_table(use_time=True):
    shape = SHAPE if use_time else SHAPE[:-1]
    return np.zeros(shape + (ACTION_COUNT,), dtype=np.float32)

# epsilon 설정
def epsilon_at(step, budget, eps_frac=EPS_FRAC):
    return max(EPS_END, EPS_START - (EPS_START - EPS_END) * step / (eps_frac * budget))


def make_policy(q, use_time=True):
    """Evaluation policy: greedy, deterministic, no access to stand_in."""
    def policy(obs, info):
        return int(q[state_from_info(info, use_time)].argmax())
    return policy

# Q-table 업데이트
def update_q(q, state, action, reward, next_state, terminated, alpha=ALPHA):
    """Do not bootstrap on terminal transitions, including timeout."""
    index = state + (action,)
    target = reward if terminated else reward + GAMMA * float(q[next_state].max())
    q[index] += alpha * (target - q[index])


def train(seed, steps, alpha=ALPHA, eps_frac=EPS_FRAC, use_time=True, results_dir=None):
    if steps < 1 or not 0 < alpha <= 1 or not 0 < eps_frac <= 1:
        raise ValueError("steps > 0; alpha and eps_frac must be in (0, 1]")
    if seed not in (0, 1, 2, 100, 101):
        raise ValueError("Use seed 100/101 for development or tuning, 0/1/2 for final runs.")
    if seed in (0, 1, 2) and steps != BUDGET:
        raise ValueError("Final seeds require exactly 1,000,000 training steps.")
    if results_dir is None:
        results_dir = (Path("results") if seed in (0, 1, 2) else
                       LOCAL_RESULTS / f"steps{steps}_alpha{alpha:g}_eps{eps_frac:g}_time{int(use_time)}")
    results_dir = Path(results_dir)
    if seed in (100, 101) and (Path("results").resolve() == results_dir.resolve()
                                or Path("results").resolve() in results_dir.resolve().parents):
        raise ValueError("Development/tuning runs must stay outside results/.")
    out = run_dir(ALGORITHM, seed, results_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output already exists: {out}. Move it before rerunning.")
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    every = max(1, steps // 50)
    save_at = {max(1, int(steps * f)) for f in (0.10, 0.25, 0.50, 1.00)}
    env, rng = EmberChaseEnv(), np.random.default_rng(seed)
    q = make_q_table(use_time)
    policy = make_policy(q, use_time)
    _, info = env.reset(seed=seed)
    state = state_from_info(info, use_time)
    start = time.perf_counter()
    train_seconds = 0.0
    chunk_start = start
    print(f"seed={seed} steps={steps:,} alpha={alpha:g} gamma={GAMMA} "
          f"eps_frac={eps_frac:g} use_time={use_time} q_shape={q.shape}", flush=True)

    try:
        for step in range(1, steps + 1):
            eps = epsilon_at(step, steps, eps_frac)
            # Epsilon-greedy action selection
            action = int(rng.integers(ACTION_COUNT)) if rng.random() < eps else int(q[state].argmax())
            _, reward, terminated, truncated, info = env.step(action)
            nxt = state_from_info(info, use_time)
            update_q(q, state, action, reward, nxt, terminated, alpha)
            if terminated or truncated:
                _, info = env.reset()
                state = state_from_info(info, use_time)
            else:
                state = nxt

            if step in save_at or step % every == 0 or step == steps:
                train_seconds += time.perf_counter() - chunk_start
                if step in save_at:
                    np.save(checkpoints / f"{ALGORITHM}_seed{seed}_step{step}.npy", q)
                if step % every == 0 or step == steps:
                    metrics = evaluate_periodic(policy)
                    append_log(ALGORITHM, seed, step, metrics, time.perf_counter() - start, results_dir)
                    if step % (every * 5) == 0 or step == steps:
                        print(f"{step:>9,}/{steps:,} eps={eps:.3f} "
                              f"prevent={metrics['prevent_rate']:.1%} catch={metrics['catch_rate']:.1%}",
                              flush=True)
                chunk_start = time.perf_counter()

        finals = evaluate_final(policy)
        elapsed = time.perf_counter() - start
        write_final(ALGORITHM, seed, steps, finals, elapsed, results_dir)
        for metrics in finals:
            print(f"{metrics['stand_in']}: prevent={metrics['prevent_rate']:.1%} "
                  f"catch={metrics['catch_rate']:.1%} timeout={metrics['timeout_rate']:.1%}")
        print(f"Training only: {train_seconds:.2f}s ({steps / max(train_seconds, 1e-9):,.0f} steps/s)")
        print(f"Total including evaluation and saving: {elapsed:.2f}s")
        print(f"Saved to {out}")
        return q, finals
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2, 100, 101), default=100)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--eps-frac", type=float, default=EPS_FRAC)
    parser.add_argument("--no-time-bin", action="store_true", help="Remove time from the Q state.")
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()
    train(args.seed, args.steps, args.alpha, args.eps_frac,
          not args.no_time_bin, args.results_dir)


if __name__ == "__main__":
    main()
