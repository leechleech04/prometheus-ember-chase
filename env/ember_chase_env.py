"""불씨 쟁탈전 환경. 독수리(에이전트)가 대역 주인공을 쫓는 틱 단위 격자 게임이다."""
import gymnasium as gym
import numpy as np

from env.grid import MOVES, Grid, load_config
from env.stand_ins import STAND_INS, StandIn

# 관측 채널 순서
ROCK, PILLAR, BEACON, EAGLE, PLAYER, TIME = range(6)


def flatten_obs(obs):
    """(6, 11, 11) 관측을 726차원 벡터로 편다."""
    return obs.reshape(-1)


class EmberChaseEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 3}

    def __init__(self, config_path=None, render_mode=None):
        self.config = load_config(config_path)
        self.render_mode = render_mode
        self.grid = Grid(self.config)
        self.max_ticks = self.config["max_ticks"]
        self.rewards = self.config["reward"]
        self.stand_in = StandIn(self.grid, self.config)

        h, w = self.grid.height, self.grid.width
        self.observation_space = gym.spaces.Box(0.0, 1.0, (6, h, w), np.float32)
        self.action_space = gym.spaces.Discrete(len(MOVES))

        # 지형 채널은 변하지 않으므로 한 번만 만들고 복사해 쓴다.
        self._base = np.zeros((6, h, w), np.float32)
        for channel, cells in ((ROCK, self.grid.rocks), (PILLAR, self.grid.pillars),
                               (BEACON, self.grid.beacons)):
            for x, y in cells:
                self._base[channel, y, x] = 1.0

        self.player = self.eagle = None
        self.ticks_left = 0
        self.outcome = None

    def reset(self, *, seed=None, options=None):
        # seed가 있을 때만 난수 생성기를 새로 만들고, 없으면 기존 것을 이어 쓴다.
        super().reset(seed=seed)
        rng = self.np_random
        kind = (options or {}).get("stand_in")
        if kind is None:
            kind = STAND_INS[int(rng.integers(len(STAND_INS)))]
        self.stand_in.reset(kind, rng)
        starts = self.grid.eagle_starts
        self.eagle = starts[int(rng.integers(len(starts)))]
        self.player = self.grid.start
        self.ticks_left = self.max_ticks
        self.outcome = None
        return self._obs(), self._info()

    def step(self, action):
        if self.player is None or self.outcome is not None:
            raise RuntimeError("에피소드가 끝났거나 시작하지 않았다. reset()을 먼저 부른다")
        action = int(action)
        if not 0 <= action < len(MOVES):
            raise ValueError(f"행동은 0~4여야 한다: {action}")

        # 둘 다 같은 시작 상태를 보고 다음 칸을 정한다.
        old_player, old_eagle = self.player, self.eagle
        self.player = self.stand_in.next_cell(old_player, old_eagle, self.np_random)
        self.eagle = self.grid.eagle_next[old_eagle][action]
        self.ticks_left -= 1

        # 포획 -> 배달 -> 시간 초과 순서로 판정한다.
        swapped = self.player == old_eagle and self.eagle == old_player
        if self.player == self.eagle or swapped:
            self.outcome = "catch"
        elif self.player in self.grid.beacons:
            self.outcome = "delivered"
        elif self.ticks_left == 0:
            self.outcome = "timeout"

        reward = self.rewards["tick"]
        if self.outcome is not None:
            reward += self.rewards[self.outcome]
        # 남은 시간이 관측에 있으므로 시간 초과도 terminated로 돌려준다.
        return self._obs(), float(reward), self.outcome is not None, False, self._info()

    def _obs(self):
        obs = self._base.copy()
        obs[EAGLE, self.eagle[1], self.eagle[0]] = 1.0
        obs[PLAYER, self.player[1], self.player[0]] = 1.0
        obs[TIME] = self.ticks_left / self.max_ticks
        return obs

    def _info(self):
        return {
            "outcome": self.outcome,
            "eagle_xy": self.eagle,
            "player_xy": self.player,
            "ticks_left": self.ticks_left,
            "stand_in": self.stand_in.kind,  # 기록용. 정책이 쓰면 안 된다
        }

    def render(self):
        if self.render_mode != "ansi":
            return None
        rows = [list(r.replace("S", ".")) for r in self.config["map"]]
        rows[self.player[1]][self.player[0]] = "@"
        rows[self.eagle[1]][self.eagle[0]] = "E"
        return "\n".join("".join(r) for r in rows)
