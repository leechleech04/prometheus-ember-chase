"""results/의 CSV를 모아 1/3 회의용 비교표와 학습 곡선을 만든다.

실행: python -m eval.compare   -> results/summary/{curves.png, final_table.csv, criteria.csv}
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# 색은 알고리즘에 고정한다. 일부 결과만 있어도 색이 바뀌지 않는다.
STYLE = {"qlearning": ("Q-learning", "#257de0"), "dqn": ("DQN", "#f47230"),
         "ppo": ("PPO", "#00b894")}
BASELINE_LABEL = {"chase": "Chase baseline", "guard": "Guard baseline"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(results_dir, name):
    """알고리즘과 시드는 폴더 이름에서 읽는다. CSV에 그 열이 없어도 된다."""
    frames = []
    for path in sorted(Path(results_dir).glob(f"*/seed*/{name}")):
        algorithm, seed = path.parent.parent.name, path.parent.name.removeprefix("seed")
        if algorithm not in STYLE:
            continue
        frame = pd.read_csv(path)
        frame["algorithm"], frame["seed"] = algorithm, int(seed)
        # final.csv에 steps, elapsed_sec이 없으면 log.csv의 마지막 줄에서 가져온다.
        log = path.with_name("log.csv")
        for column in ("steps", "elapsed_sec"):
            if column not in frame:
                frame[column] = pd.read_csv(log)[column].iloc[-1] if log.exists() else float("nan")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def curve(log):
    """알고리즘, 스텝별로 시드들의 평균과 표준편차(표본, ddof=1)."""
    return (log.groupby(["algorithm", "steps"])["prevent_rate"]
            .agg(["mean", "std", "count"]).reset_index())


def final_table(final):
    """시드마다 대역 A, B, C를 평균한 뒤 시드 간 평균과 표준편차를 구한다."""
    per_seed = final.groupby(["algorithm", "seed"])["prevent_rate"].mean()
    table = per_seed.groupby("algorithm").agg(["mean", "std", "count"])
    table.columns = ["prevent_mean", "prevent_std", "seeds"]
    table["catch_mean"] = final.groupby("algorithm")["catch_rate"].mean()
    for rate in ("prevent", "catch"):
        by_stand_in = final.pivot_table(index="algorithm", columns="stand_in", values=f"{rate}_rate")
        table = table.join(by_stand_in.add_prefix(f"{rate}_"))
    table["elapsed_sec_mean"] = (final.groupby(["algorithm", "seed"])["elapsed_sec"].first()
                                 .groupby("algorithm").mean())
    return table.sort_values("prevent_mean", ascending=False).round(4)


def criteria(table, curves):
    """승자 기준 1~5번의 수치. 학습 속도는 시드 평균 곡선으로 계산한다."""
    target = 0.9 * table["prevent_mean"].max()
    steps = {}
    for algorithm in table.index:
        c = curves[(curves["algorithm"] == algorithm) & (curves["mean"] >= target)]
        steps[algorithm] = c["steps"].min() if len(c) else None
    out = table[["prevent_mean", "catch_mean"]].copy()
    out["steps_to_90pct_of_best"] = pd.Series(steps, dtype="Int64")
    out["prevent_std"] = table["prevent_std"]
    out["elapsed_sec_mean"] = table["elapsed_sec_mean"]
    return out


def plot(curves, baselines, path):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    fig.patch.set_facecolor("white")
    for algorithm, (label, color) in STYLE.items():
        c = curves[curves["algorithm"] == algorithm]
        if c.empty:
            continue
        std = c["std"].fillna(0)
        ax.fill_between(c["steps"], (c["mean"] - std).clip(0, 1), (c["mean"] + std).clip(0, 1),
                        color=color, alpha=0.15, linewidth=0)
        seeds = int(c["count"].max())
        ax.plot(c["steps"], c["mean"], color=color, linewidth=2, label=f"{label} (n={seeds} seeds)")
    if baselines is not None:
        means = baselines.groupby("baseline")["prevent_rate"].mean()
        for (name, label), dash in zip(BASELINE_LABEL.items(), ("--", ":")):
            if name in means:
                ax.axhline(means[name], color=MUTED, linewidth=1.2, linestyle=dash,
                           label=f"{label} ({means[name]:.0%})")
    ax.set(ylim=(0, 1), xlabel="Training steps", ylabel="Delivery prevention rate")
    ax.set_title("Learning curves (mean ± SD across seeds)", loc="left", color=INK, fontsize=12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v else "0"))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    results = Path(parser.parse_args().results)
    log, final = load(results, "log.csv"), load(results, "final.csv")
    if log.empty and final.empty:
        raise SystemExit(f"{results}에 알고리즘 결과가 없다")
    out = results / "summary"
    out.mkdir(exist_ok=True)
    curves = None
    if not log.empty:
        curves = curve(log)
        path = results / "baselines.csv"
        plot(curves, pd.read_csv(path) if path.exists() else None, out / "curves.png")
    if not final.empty:
        table = final_table(final)
        table.to_csv(out / "final_table.csv")
        print(table.to_string())
        if curves is not None:
            crit = criteria(table, curves)
            crit.to_csv(out / "criteria.csv")
            print("\n승자 기준\n" + crit.to_string())
        for algorithm, n in table["seeds"].items():
            if n != 3:
                print(f"주의: {algorithm}의 최종 결과가 시드 {n}개뿐이다")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
