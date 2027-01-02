"""PPO 학습 (Stable-Baselines3). 저장소 최상위 폴더에서 실행한다.

조정: python -m algos.ppo.train --seed 100 --learning-rate 3e-4
        -> tuning_runs/<설정 이름>/ppo/seed100/
최종: python -m algos.ppo.train --seed 0 --final
        -> results/ppo/seed0/
"""
import argparse
import shutil
import time
from pathlib import Path

import torch
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from env.ember_chase_env import EmberChaseEnv, flatten_obs
from eval.evaluate import append_log, evaluate_final, evaluate_periodic, run_dir, write_final

ALGO = "ppo"
BUDGET = 1_000_000
N_ENVS = 8
GAMMA = 0.99  # README 규칙: 세 알고리즘 모두 0.99
FINAL_SEEDS = (0, 1, 2)
TUNING_SEEDS = (100, 101)


def make_policy(model):
    return lambda obs, info: int(model.predict(flatten_obs(obs), deterministic=True)[0])


class EvalCallback(BaseCallback):
    """예산의 1/50마다 주기 평가, 10/25/50% 시점에 체크포인트 저장."""

    def __init__(self, seed, budget, results_dir):
        super().__init__()
        self.seed, self.results_dir = seed, results_dir
        self.every = budget // 50
        self.save_at = [int(budget * f) for f in (0.10, 0.25, 0.50)]
        self.checkpoints = run_dir(ALGO, seed, results_dir) / "checkpoints"
        self.last = 0
        self.eval_sec = 0.0
        self.t0 = time.time()

    def elapsed(self):
        return time.time() - self.t0

    def _on_step(self):
        # 환경이 8개라 num_timesteps는 8씩 늘어난다. 이미 모든 환경의 합이다.
        if self.save_at and self.num_timesteps >= self.save_at[0]:
            self.model.save(self.checkpoints / f"{ALGO}_seed{self.seed}_step{self.save_at.pop(0)}")
        if self.num_timesteps - self.last >= self.every:
            self.last = self.num_timesteps
            start = time.time()
            metrics = evaluate_periodic(make_policy(self.model))
            self.eval_sec += time.time() - start
            append_log(ALGO, self.seed, self.num_timesteps, metrics, self.elapsed(),
                       self.results_dir)
        return True


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=BUDGET)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--tag", help="tuning_runs/ 아래 폴더 이름. 없으면 설정값으로 만든다")
    p.add_argument("--final", action="store_true", help="최종 시드 0, 1, 2 학습 (results/에 저장)")
    p.add_argument("--overwrite", action="store_true", help="같은 실행 폴더를 지우고 다시 돌린다")
    args = p.parse_args()

    if args.final:
        if args.seed not in FINAL_SEEDS:
            p.error(f"--final의 시드는 {FINAL_SEEDS} 중 하나여야 한다")
        if args.steps != BUDGET:
            p.error(f"--final의 학습량은 {BUDGET} 스텝이다")
        if args.tag:
            p.error("--final은 results/에 저장하므로 --tag를 쓰지 않는다")
    elif args.seed not in TUNING_SEEDS:
        p.error(f"조정에는 시드 {TUNING_SEEDS}만 쓴다. 최종 학습이면 --final을 붙인다")
    return args


def results_root(args):
    if args.final:
        return Path("results")
    tag = args.tag or (f"lr{args.learning_rate:g}_ent{args.ent_coef:g}"
                       f"_ep{args.n_epochs}_steps{args.steps}")
    root = Path("tuning_runs")
    root.mkdir(exist_ok=True)
    # 조정 결과는 커밋하지 않는다. 폴더가 스스로를 git에서 제외한다.
    (root / ".gitignore").write_text("*\n", encoding="utf-8")
    return root / tag


def main():
    args = parse_args()
    torch.set_num_threads(1)

    results_dir = results_root(args)
    out = run_dir(ALGO, args.seed, results_dir)
    if (out / "log.csv").exists():
        if not args.overwrite:
            raise SystemExit(f"{out}에 이미 결과가 있다. 다시 돌리려면 --overwrite")
        shutil.rmtree(out)  # append_log는 이어 쓰므로 지우고 시작한다
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    vec = make_vec_env(lambda: FlattenObservation(EmberChaseEnv()), n_envs=N_ENVS,
                       seed=args.seed)
    model = PPO("MlpPolicy", vec, seed=args.seed, device="cpu",
                n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
                learning_rate=args.learning_rate, gamma=GAMMA, gae_lambda=args.gae_lambda,
                clip_range=args.clip_range, ent_coef=args.ent_coef,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])))
    callback = EvalCallback(args.seed, args.steps, results_dir)
    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(out / "checkpoints" / f"{ALGO}_seed{args.seed}_step{args.steps}")

    finals = evaluate_final(make_policy(model))
    elapsed = callback.elapsed()
    write_final(ALGO, args.seed, model.num_timesteps, finals, elapsed, results_dir)

    for m in finals:
        print(f"{m['stand_in']}: 저지율 {m['prevent_rate']:.1%}, 포획률 {m['catch_rate']:.1%}")
    print(f"평균: 저지율 {sum(m['prevent_rate'] for m in finals) / 3:.1%}, "
          f"포획률 {sum(m['catch_rate'] for m in finals) / 3:.1%}")
    print(f"걸린 시간 {elapsed:.0f}초 (주기 평가 {callback.eval_sec:.0f}초 포함), "
          f"스텝 {model.num_timesteps:,}, 저장 {out}")


if __name__ == "__main__":
    main()
