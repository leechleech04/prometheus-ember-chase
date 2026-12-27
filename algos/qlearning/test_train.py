"""Local tests for the Q-learning implementation (not the shared environment)."""
import numpy as np
import pytest

from algos.qlearning.train import (
    epsilon_at, make_policy, make_q_table, state_from_info, update_q,
)
from env.tabular import SHAPE


def test_table_and_state_shapes():
    info = {"eagle_xy": (3, 4), "player_xy": (5, 6), "ticks_left": 65}
    full = make_q_table()
    assert full.shape == SHAPE + (5,)
    assert full.dtype == np.float32
    assert state_from_info(info) == (3, 4, 5, 6, 4)
    assert make_q_table(False).shape == SHAPE[:-1] + (5,)
    assert state_from_info(info, False) == (3, 4, 5, 6)


def test_epsilon_schedule():
    assert epsilon_at(0, 100) == pytest.approx(1.0)
    assert epsilon_at(25, 100) == pytest.approx(0.525)
    assert epsilon_at(50, 100) == pytest.approx(0.05)
    assert epsilon_at(100, 100) == pytest.approx(0.05)


@pytest.mark.parametrize("terminated, expected", [(True, 1.0), (False, 1.495)])
def test_q_update(terminated, expected):
    q = make_q_table()
    s, nxt = (0, 0, 1, 1, 4), (1, 0, 1, 2, 4)
    q[nxt + (2,)] = 5.0
    update_q(q, s, 3, 10.0, nxt, terminated, alpha=0.1)
    assert q[s + (3,)] == pytest.approx(expected)
    assert np.count_nonzero(q[s]) == 1


def test_greedy_policy_only_uses_observable_state():
    info = {"eagle_xy": (3, 4), "player_xy": (5, 6), "ticks_left": 13}
    q = make_q_table()
    q[state_from_info(info) + (4,)] = 2
    policy = make_policy(q)
    for stand_in in ("A", "B", "C"):
        assert policy(None, {**info, "stand_in": stand_in}) == 4
    assert policy(None, info) == 4
