import csv

import pandas as pd
import pytest

from env.grid import Grid, load_config
from eval import compare
from eval.baselines import chase_policy, guard_policy, mean_prevent
from eval.evaluate import (FINAL_COLUMNS, LOG_COLUMNS, append_log, evaluate, evaluate_final,
                           evaluate_periodic, write_final)


@pytest.fixture(scope="module")
def grid():
    return Grid(load_config())


def test_rates_add_up_and_repeat(grid):
    policy = chase_policy(grid)
    m = evaluate(policy, 60, 123)
    assert m == evaluate(policy, 60, 123)
    assert m["prevent_rate"] == pytest.approx(m["catch_rate"] + m["timeout_rate"])
    assert m["prevent_rate"] + m["delivered_rate"] == pytest.approx(1)


def test_policy_cannot_see_stand_in():
    def policy(obs, info):
        assert set(info) == {"eagle_xy", "player_xy", "ticks_left"}
        return 4
    evaluate(policy, 3, 0)


def test_baselines_leave_room_to_learn(grid):
    for make in (chase_policy, guard_policy):
        assert 0.2 < mean_prevent(evaluate_final(make(grid))) <= 0.9


def test_csv_and_compare(grid, tmp_path, monkeypatch):
    policy = chase_policy(grid)
    metrics, finals = evaluate_periodic(policy), evaluate_final(policy)
    for algorithm in ("dqn", "ppo"):
        for seed in range(3):
            for steps in (20000, 40000):
                append_log(algorithm, seed, steps, metrics, 1.5, tmp_path)
            write_final(algorithm, seed, 40000, finals, 3.0, tmp_path)
    folder = tmp_path / "dqn" / "seed0"
    rows = list(csv.reader(open(folder / "log.csv", encoding="utf-8")))
    assert tuple(rows[0]) == LOG_COLUMNS and len(rows) == 3
    rows = list(csv.reader(open(folder / "final.csv", encoding="utf-8")))
    assert tuple(rows[0]) == FINAL_COLUMNS and [r[-1] for r in rows[1:]] == ["A", "B", "C"]

    monkeypatch.setattr("sys.argv", ["compare", "--results", str(tmp_path)])
    compare.main()
    table = pd.read_csv(tmp_path / "summary" / "final_table.csv", index_col=0)
    assert table.loc["dqn", "seeds"] == 3
    assert table.loc["dqn", "prevent_mean"] == pytest.approx(mean_prevent(finals), abs=1e-3)
    catch = sum(m["catch_rate"] for m in finals) / 3
    crit = pd.read_csv(tmp_path / "summary" / "criteria.csv", index_col=0)
    assert crit.loc["dqn", "catch_mean"] == pytest.approx(catch, abs=1e-3)
    assert (tmp_path / "summary" / "curves.png").exists()


def test_compare_accepts_final_csv_without_id_columns(grid, tmp_path, monkeypatch):
    """팀 가이드의 뼈대는 evaluate_final 결과를 그대로 저장한다."""
    policy = chase_policy(grid)
    finals = evaluate_final(policy)
    for seed in range(3):
        append_log("ppo", seed, 1000, evaluate_periodic(policy), 7.5, tmp_path)
        pd.DataFrame(finals).to_csv(tmp_path / "ppo" / f"seed{seed}" / "final.csv", index=False)
    monkeypatch.setattr("sys.argv", ["compare", "--results", str(tmp_path)])
    compare.main()
    table = pd.read_csv(tmp_path / "summary" / "final_table.csv", index_col=0)
    assert table.loc["ppo", "seeds"] == 3 and table.loc["ppo", "elapsed_sec_mean"] == 7.5
