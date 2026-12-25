import copy

import numpy as np
import pytest
import yaml
from gymnasium.utils.env_checker import check_env

from env.ember_chase_env import EmberChaseEnv, flatten_obs
from env.grid import Grid, load_config, manhattan
from env.stand_ins import StandIn
from env.tabular import SHAPE, tabular_state

UP, DOWN, LEFT, RIGHT, STAY = range(5)


@pytest.fixture
def env():
    return EmberChaseEnv()


def place(env, player, eagle, player_next, seed=0):
    """위치를 직접 놓고, 주인공이 다음 틱에 갈 칸을 고정한다."""
    env.reset(seed=seed)
    env.player, env.eagle = player, eagle
    env.stand_in.next_cell = lambda p, e, rng: player_next


# ---- 규칙 ----

def test_rock_blocks_player_only(env):
    assert (3, 2) in env.grid.rocks
    assert env.grid.player_next[(3, 1)][DOWN] == (3, 1)
    assert env.grid.eagle_next[(3, 1)][DOWN] == (3, 2)


def test_pillar_and_wall_block_both(env):
    assert (8, 2) in env.grid.pillars
    for table in (env.grid.player_next, env.grid.eagle_next):
        assert table[(8, 1)][DOWN] == (8, 1)
        assert table[(0, 0)][UP] == (0, 0)
        assert table[(0, 0)][LEFT] == (0, 0)


def test_action_numbers(env):
    row = env.grid.eagle_next[(5, 1)]
    assert row == ((5, 0), (5, 2), (4, 1), (6, 1), (5, 1))


def test_same_cell_is_catch(env):
    place(env, (0, 1), (2, 1), (1, 1))
    _, reward, terminated, truncated, info = env.step(LEFT)
    assert info["outcome"] == "catch" and terminated and not truncated
    assert reward == pytest.approx(9.99)


def test_swap_is_catch(env):
    place(env, (0, 1), (1, 1), (1, 1))
    *_, info = env.step(LEFT)
    assert info["outcome"] == "catch"


def test_following_into_vacated_cell_is_not_catch(env):
    place(env, (1, 1), (0, 1), (2, 1))
    _, reward, terminated, _, info = env.step(RIGHT)
    assert info["outcome"] is None and not terminated
    assert reward == pytest.approx(-0.01)


def test_either_beacon_delivers(env):
    assert set(env.grid.beacons) == {(10, 4), (4, 10)}
    for beacon, before in (((10, 4), (10, 3)), ((4, 10), (3, 10))):
        place(env, before, (0, 5), beacon)
        _, reward, terminated, _, info = env.step(STAY)
        assert info["outcome"] == "delivered" and terminated
        assert reward == pytest.approx(-10.01)


def test_catch_beats_delivery(env):
    place(env, (10, 3), (10, 5), (10, 4))
    *_, info = env.step(UP)
    assert info["outcome"] == "catch"


def test_timeout_at_tick_65(env):
    place(env, (0, 0), (5, 9), (0, 0))
    for _ in range(64):
        _, _, terminated, _, info = env.step(STAY)
        assert not terminated
    _, reward, terminated, truncated, info = env.step(STAY)
    assert info["outcome"] == "timeout" and terminated and not truncated
    assert reward == pytest.approx(-0.01)


def test_eagle_start_cells(env):
    seen = {env.reset(seed=s)[1]["eagle_xy"] for s in range(500)}
    assert len(seen) > 40
    for cell in seen:
        assert cell not in env.grid.rocks | env.grid.pillars
        assert all(manhattan(cell, a) >= 4 for a in (env.grid.start, *env.grid.beacons))


def test_step_after_end_raises(env):
    place(env, (0, 1), (1, 1), (1, 1))
    env.step(LEFT)
    with pytest.raises(RuntimeError):
        env.step(STAY)


# ---- 대역 ----

def quiet_stand_in(kind, target=0, **changes):
    config = load_config()
    config["stand_in"] = {"pause": 0.0, "noise": 0.0, "caution_dist": 3, **changes}
    stand_in = StandIn(Grid(config), config)
    stand_in.reset(kind, np.random.default_rng(0))
    stand_in.target = target
    return stand_in


@pytest.mark.parametrize("target", [0, 1])
def test_a_walks_shortest_path_and_keeps_target(target):
    s, rng = quiet_stand_in("A", target), np.random.default_rng(1)
    cell = s.grid.start
    steps = s.grid.player_dist[target][cell]
    assert steps == 14
    for _ in range(steps):
        cell = s.next_cell(cell, (0, 9), rng)
    assert cell == s.grid.beacons[target] and s.target == target


def test_a_uses_random_tie_break():
    s, rng = quiet_stand_in("A"), np.random.default_rng(1)
    assert len({s.next_cell((0, 0), (5, 9), rng) for _ in range(50)}) == 2


@pytest.mark.parametrize("kind", ["A", "B", "C"])
def test_pause_applies_to_all(kind):
    s = quiet_stand_in(kind, pause=1.0, noise=1.0)
    assert s.next_cell((1, 1), (5, 9), np.random.default_rng(0)) == (1, 1)


def test_b_noise_goes_any_direction():
    s, rng = quiet_stand_in("B", noise=1.0), np.random.default_rng(0)
    assert {s.next_cell((1, 1), (5, 9), rng) for _ in range(100)} == {(1, 0), (1, 2), (0, 1), (2, 1)}


def test_c_moves_away_when_eagle_is_near():
    s, rng = quiet_stand_in("C"), np.random.default_rng(0)
    for _ in range(30):
        n = s.next_cell((5, 1), (7, 1), rng)
        assert manhattan(n, (7, 1)) == 3


def test_c_acts_like_a_when_cornered():
    s = quiet_stand_in("C")
    # (0, 0) 구석에서는 (2, 0) 독수리에게서 아래로만 멀어질 수 있다
    assert s.next_cell((0, 0), (2, 0), np.random.default_rng(0)) == (0, 1)
    # (1, 1) 독수리에게서는 멀어질 칸이 없다. 최단 경로로 움직인다
    n = s.next_cell((0, 0), (1, 1), np.random.default_rng(0))
    assert n in {(1, 0), (0, 1)}


def test_c_switches_to_better_beacon():
    s = quiet_stand_in("C", target=0)
    near_first = s.grid.beacons[0]
    s.next_cell((0, 0), near_first, np.random.default_rng(0))
    assert s.target == 1


# ---- 재현성과 인터페이스 ----

def rollout(env, seed, actions, options=None):
    trace = []
    obs, info = env.reset(seed=seed, options=options)
    trace.append((obs.tobytes(), info))
    for a in actions:
        obs, reward, terminated, _, info = env.step(a)
        trace.append((obs.tobytes(), reward, info))
        if terminated:
            break
    return trace


def test_same_seed_same_episode():
    actions = np.random.default_rng(5).integers(0, 5, 65)
    for seed in range(30):
        assert rollout(EmberChaseEnv(), seed, actions) == rollout(EmberChaseEnv(), seed, actions)


def test_reset_without_seed_continues_rng():
    a, b = EmberChaseEnv(), EmberChaseEnv()
    a.reset(seed=7), b.reset(seed=7)
    seq_a = [(i["eagle_xy"], i["stand_in"]) for i in (a.reset()[1] for _ in range(20))]
    seq_b = [(i["eagle_xy"], i["stand_in"]) for i in (b.reset()[1] for _ in range(20))]
    assert seq_a == seq_b and len(set(seq_a)) > 5


def test_check_env():
    check_env(EmberChaseEnv(), skip_render_check=True)


def test_observation_and_info(env):
    obs, info = env.reset(seed=0, options={"stand_in": "B"})
    assert obs.shape == (6, 11, 11) and obs.dtype == np.float32
    assert flatten_obs(obs).shape == (726,)
    assert set(info) == {"outcome", "eagle_xy", "player_xy", "ticks_left", "stand_in"}
    assert info["stand_in"] == "B" and info["ticks_left"] == 65
    ex, ey = info["eagle_xy"]
    px, py = info["player_xy"]
    assert obs[3, ey, ex] == 1 and obs[3].sum() == 1
    assert obs[4, py, px] == 1 and obs[4].sum() == 1
    assert obs[0, 2, 3] == 1 and obs[1, 2, 8] == 1 and obs[2, 4, 10] == 1
    assert (obs[5] == 1).all()
    obs[:] = 9  # 돌려준 관측을 바꿔도 환경은 그대로여야 한다
    assert env.reset(seed=0)[0].max() == 1


def test_stand_ins_drawn_evenly(env):
    env.reset(seed=0)
    kinds = [env.reset()[1]["stand_in"] for _ in range(3000)]
    assert all(900 < kinds.count(k) < 1100 for k in "ABC")


def test_bad_stand_in_raises(env):
    with pytest.raises(ValueError):
        env.reset(options={"stand_in": "D"})


def test_tabular_state():
    info = {"eagle_xy": (3, 4), "player_xy": (5, 6), "ticks_left": 65}
    assert tabular_state(info) == (3, 4, 5, 6, 4)
    assert tabular_state({**info, "ticks_left": 12})[-1] == 0
    assert tabular_state({**info, "ticks_left": 13})[-1] == 1
    assert int(np.prod(SHAPE)) == 73205


def test_config_path(tmp_path):
    config = copy.deepcopy(load_config())
    config["max_ticks"] = 3
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert EmberChaseEnv(config_path=path).reset(seed=0)[1]["ticks_left"] == 3


def test_1000_random_episodes(env):
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    for _ in range(1000):
        env.reset()
        for tick in range(1, 66):
            _, _, terminated, _, info = env.step(rng.integers(5))
            if terminated:
                break
        assert terminated and info["outcome"] in {"catch", "delivered", "timeout"}
