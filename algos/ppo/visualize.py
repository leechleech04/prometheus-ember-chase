"""학습을 눈으로 보는 도구. 저장소 최상위 폴더에서 python -m algos.ppo.visualize

curves.png: 조정 단계별 학습 곡선 (시드 평균, 끝난 실행만)
replay.gif: 학습 10% 독수리(위)와 100% 독수리(아래)가 대역 A, B, C를 쫓는 모습
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from algos.ppo.load import load_policy
from algos.ppo.train import make_policy
from env.ember_chase_env import EmberChaseEnv
from env.stand_ins import STAND_INS

BASE = "lr0.0003_ent0.01_ep10_steps1000000"
# (제목, {범례: 실행 폴더 이름 후보})
STAGES = (
    ("learning_rate", {"1e-3": ["lr0.001_ent0.01_ep10_steps1000000"], "3e-4": [BASE],
                       "1e-4": ["lr0.0001_ent0.01_ep10_steps1000000"]}),
    ("ent_coef", {"0": ["lr0.0003_ent0_ep10_steps1000000"], "0.01": [BASE],
                  "0.03": ["lr0.0003_ent0.03_ep10_steps1000000"]}),
    ("n_epochs", {"4": ["lr0.0003_ent0.01_ep4_steps1000000"], "10": [BASE],
                  "20": ["lr0.0003_ent0.01_ep20_rerun"]}),
)
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")

CELL, GAP, HEAD, SIDE, EPISODES = 24, 14, 52, 92, 4
OUTCOME = {"catch": "잡았다", "delivered": "배달됨", "timeout": "시간 초과"}


def curves(root, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=150, sharey=True)
    for ax, (title, runs) in zip(axes, STAGES):
        for (label, names), color in zip(runs.items(), COLORS):
            # 최종 평가까지 끝난 실행만 그린다.
            logs = [pd.read_csv(f.with_name("log.csv"))
                    for n in names for f in root.glob(f"{n}/ppo/seed*/final.csv")]
            if not logs:
                continue
            mean = pd.concat(logs).groupby("steps")["prevent_rate"].mean()
            ax.plot(mean.index / 1e6, mean, color=color, linewidth=2, label=label)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set(ylim=(0, 1), xlabel="Training steps (M)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("Delivery prevention rate (seed mean)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def play(model, kind, seed):
    """한 판의 (독수리 칸, 주인공 칸, 결과) 목록."""
    env, policy = EmberChaseEnv(), make_policy(model)
    obs, info = env.reset(seed=seed, options={"stand_in": kind})
    frames, done = [(info["eagle_xy"], info["player_xy"], None)], False
    while not done:
        obs, _, done, _, info = env.step(policy(obs, info))
        frames.append((info["eagle_xy"], info["player_xy"], info["outcome"]))
    return frames


def draw_board(draw, grid, left, top, frame, font):
    eagle, player, outcome = frame

    def box(cell, inset):
        x, y = left + cell[0] * CELL, top + cell[1] * CELL
        return [x + inset, y + inset, x + CELL - inset, y + CELL - inset]

    for x in range(grid.width):
        for y in range(grid.height):
            fill = "#f5f3ee"
            if (x, y) in grid.beacons:
                fill = "#ffd24a"
            elif (x, y) in grid.rocks:
                fill = "#b9b2a6"
            elif (x, y) in grid.pillars:
                fill = "#4a4640"
            draw.rectangle(box((x, y), 0), fill=fill, outline="#dcd8cf")
    draw.ellipse(box(player, 4), fill="#2a78d6")
    draw.polygon([(box(eagle, 2)[0], box(eagle, 2)[1]), (box(eagle, 2)[2], box(eagle, 2)[1]),
                  (left + eagle[0] * CELL + CELL / 2, box(eagle, 2)[3])], fill="#c8321e")
    if outcome:
        middle = (left + grid.width * CELL / 2, top + grid.height * CELL / 2)
        area = draw.textbbox(middle, OUTCOME[outcome], font=font, anchor="mm")
        draw.rectangle([area[0] - 8, area[1] - 6, area[2] + 8, area[3] + 6], fill="#1f1f1f")
        draw.text(middle, OUTCOME[outcome], font=font, fill="white", anchor="mm")


def replay(run, out):
    seed_name = run.name  # seed100
    checkpoints = run / "checkpoints"
    rows = [(label, load_policy(checkpoints / f"ppo_{seed_name}_step{step}.zip"))
            for label, step in (("10만 스텝", 100_000), ("100만 스텝", 1_000_000))]
    grid = EmberChaseEnv().grid
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 15)
    board_w, board_h = grid.width * CELL, grid.height * CELL
    size = (SIDE + 3 * (board_w + GAP), HEAD + 2 * (board_h + GAP))

    images, durations = [], []
    for episode in range(EPISODES):  # 판 번호를 seed로 쓴다. 잘 된 판을 고르지 않는다.
        games = [[play(model, kind, episode) for kind in STAND_INS] for _, model in rows]
        length = max(len(g) for row in games for g in row)
        for t in range(length):
            image = Image.new("RGB", size, "white")
            draw = ImageDraw.Draw(image)
            draw.text((8, 8), f"{episode + 1}번째 판 · {t}틱    빨간 삼각형: 독수리   "
                      "파란 원: 주인공   노랑: 봉화대", font=font, fill="#1f1f1f")
            for col, kind in enumerate(STAND_INS):
                draw.text((SIDE + col * (board_w + GAP), 30), f"대역 {kind}", font=font,
                          fill="#1f1f1f")
            for r, ((label, _), row) in enumerate(zip(rows, games)):
                top = HEAD + r * (board_h + GAP)
                draw.text((8, top + board_h / 2), label, font=font, fill="#1f1f1f", anchor="lm")
                for col, game in enumerate(row):
                    draw_board(draw, grid, SIDE + col * (board_w + GAP), top,
                               game[min(t, len(game) - 1)], font)
            images.append(image)
            durations.append(1500 if t == length - 1 else 250)
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations, loop=0)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=f"tuning_runs/{BASE}/ppo/seed100",
                   help="애니메이션에 쓸 실행 폴더")
    args = p.parse_args()
    torch.set_num_threads(1)
    root = Path("tuning_runs")
    out = root / "_viz"  # tuning_runs/는 커밋되지 않는다
    out.mkdir(parents=True, exist_ok=True)
    curves(root, out / "curves.png")
    replay(Path(args.run), out / "replay.gif")
    print(f"저장: {out / 'curves.png'}, {out / 'replay.gif'}")


if __name__ == "__main__":
    main()
