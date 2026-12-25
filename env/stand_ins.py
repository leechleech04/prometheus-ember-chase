"""규칙으로 움직이는 대역 주인공 A(최단경로), B(흔들림), C(조심)."""
from env.grid import manhattan

STAND_INS = ("A", "B", "C")


class StandIn:
    def __init__(self, grid, config):
        self.grid = grid
        self.pause = config["stand_in"]["pause"]
        self.noise = config["stand_in"]["noise"]
        self.caution_dist = config["stand_in"]["caution_dist"]
        self.kind = None
        self.target = None  # 목표 봉화대 번호. 관측과 info에는 넣지 않는다

    def reset(self, kind, rng):
        if kind not in STAND_INS:
            raise ValueError(f"대역은 {STAND_INS} 중 하나여야 한다: {kind!r}")
        self.kind = kind
        self.target = int(rng.integers(len(self.grid.beacons)))

    def next_cell(self, player, eagle, rng):
        """같은 시작 상태(player, eagle)를 보고 주인공의 다음 칸을 정한다."""
        # 1. C는 더 유리한 봉화대로 목표를 바꾼다. 같으면 기존 목표를 지킨다.
        if self.kind == "C":
            self._retarget(player, eagle)
        # 2. 멈칫
        if rng.random() < self.pause:
            return player
        # 3. B의 흔들림
        nexts = self.grid.player_next[player]
        if self.kind == "B" and rng.random() < self.noise:
            return nexts[int(rng.integers(4))]
        # 4. C는 독수리가 가까우면 멀어지는 칸 중에서 고른다. 없으면 A처럼 움직인다.
        candidates = nexts
        if self.kind == "C":
            now = manhattan(player, eagle)
            if now <= self.caution_dist:
                candidates = [c for c in nexts if manhattan(c, eagle) > now] or nexts
        return self._closest(candidates, rng)

    def _retarget(self, player, eagle):
        scores = [
            manhattan(eagle, beacon) - dist[player]
            for beacon, dist in zip(self.grid.beacons, self.grid.player_dist)
        ]
        best = max(scores)
        if scores[self.target] < best:
            self.target = scores.index(best)

    def _closest(self, candidates, rng):
        # 5. 똑같이 좋은 칸이 여러 개면 무작위로 고른다.
        dist = self.grid.player_dist[self.target]
        best = min(dist[c] for c in candidates)
        ties = list(dict.fromkeys(c for c in candidates if dist[c] == best))
        return ties[0] if len(ties) == 1 else ties[int(rng.integers(len(ties)))]
