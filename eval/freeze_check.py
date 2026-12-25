"""동결 조건 점검. 이 파일의 Q러닝은 환경 점검용이며 도현의 비교 실험과 별개다.

실행: python -m eval.freeze_check [--steps 1000000] [--seeds 100 101]
"""
import argparse
import platform
import time

import numpy as np

from env.ember_chase_env import EmberChaseEnv
from env.tabular import SHAPE, tabular_state
from eval.baselines import mean_prevent, print_table, run_baselines
from eval.evaluate import evaluate_final


def quick_q_learning(steps, seed, lr=0.2, gamma=0.99, eps_end=0.05):
    env, rng = EmberChaseEnv(), np.random.default_rng(seed)
    q = np.zeros(SHAPE + (5,))
    _, info = env.reset(seed=seed)
    state = tabular_state(info)
    for t in range(steps):
        eps = max(eps_end, 1 - t / (steps * 0.5))
        action = int(rng.integers(5)) if rng.random() < eps else int(q[state].argmax())
        _, reward, done, _, info = env.step(action)
        nxt = tabular_state(info)
        target = reward if done else reward + gamma * q[nxt].max()
        q[state][action] += lr * (target - q[state][action])
        state = tabular_state(env.reset()[1]) if done else nxt
    return lambda obs, info: int(q[tabular_state(info)].argmax())


def measure_speed(steps=100_000):
    env, actions = EmberChaseEnv(), np.random.default_rng(0).integers(0, 5, steps)
    env.reset(seed=0)
    start = time.perf_counter()
    for a in actions:
        if env.step(a)[2]:
            env.reset()
    return steps / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100])
    args = parser.parse_args()

    print(f"환경 속도: 초당 {measure_speed():,.0f} 스텝 "
          f"({platform.system()} {platform.machine()}, Python {platform.python_version()})")
    results = run_baselines()
    q_names = []
    for seed in args.seeds:
        start = time.perf_counter()
        policy = quick_q_learning(args.steps, seed)
        name = f"q_seed{seed}"
        q_names.append(name)
        results[name] = evaluate_final(policy)
        print(f"{name}: {args.steps:,} 스텝, {time.perf_counter() - start:.0f}초")
    print_table(results)

    chase, guard = mean_prevent(results["chase"]), mean_prevent(results["guard"])
    q_mean = np.mean([mean_prevent(results[n]) for n in q_names])
    checks = {
        "단순 추격 평균 저지율 90% 이하": chase <= 0.9,
        "봉화대 지키기 평균 저지율 90% 이하": guard <= 0.9,
        "Q러닝 평균 저지율이 단순 추격보다 높음": q_mean > chase,
    }
    for text, ok in checks.items():
        print(f"[{'통과' if ok else '실패'}] {text}")
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
