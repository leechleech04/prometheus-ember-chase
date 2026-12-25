"""config.yaml을 읽어 맵, 이동표, 최단 거리표를 미리 만든다."""
from collections import deque
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"

# 행동 번호: 0 위, 1 아래, 2 왼쪽, 3 오른쪽, 4 제자리
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))
STAY = 4


def load_config(config_path=None):
    with open(config_path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Grid:
    """좌표는 모두 (x, y) 튜플이다."""

    def __init__(self, config):
        rows = config["map"]
        self.height, self.width = len(rows), len(rows[0])
        if any(len(r) != self.width for r in rows):
            raise ValueError("맵의 모든 줄은 길이가 같아야 한다")
        cells = {(x, y): ch for y, row in enumerate(rows) for x, ch in enumerate(row)}
        unknown = set(cells.values()) - set("SBRP.")
        if unknown:
            raise ValueError(f"맵에 모르는 글자가 있다: {sorted(unknown)}")

        def find(ch):
            return tuple(c for c, v in cells.items() if v == ch)

        starts = find("S")
        self.beacons = find("B")
        self.rocks = frozenset(find("R"))
        self.pillars = frozenset(find("P"))
        if len(starts) != 1 or not self.beacons:
            raise ValueError("맵에는 S 1개와 B 1개 이상이 필요하다")
        self.start = starts[0]

        # next_cell[칸][행동]. 막힌 칸으로 가면 제자리다.
        self.player_next = self._move_table(self.rocks | self.pillars)
        self.eagle_next = self._move_table(self.pillars)
        # dist[봉화대 번호][칸]. 닿을 수 없는 칸은 키가 없다.
        self.player_dist = [self._bfs(b, self.player_next) for b in self.beacons]
        self.eagle_dist = [self._bfs(b, self.eagle_next) for b in self.beacons]
        for beacon, dist in zip(self.beacons, self.player_dist):
            if self.start not in dist:
                raise ValueError(f"주인공이 봉화대 {beacon}에 갈 수 없는 맵이다")

        min_dist = config["eagle_min_dist"]
        anchors = (self.start, *self.beacons)
        self.eagle_starts = [
            c for c, ch in cells.items()
            if ch == "." and all(manhattan(c, a) >= min_dist for a in anchors)
        ]
        if not self.eagle_starts:
            raise ValueError("독수리가 시작할 수 있는 칸이 없다")

    def _move_table(self, blocked):
        table = {}
        for y in range(self.height):
            for x in range(self.width):
                if (x, y) in blocked:
                    continue
                row = []
                for dx, dy in MOVES:
                    n = (x + dx, y + dy)
                    inside = 0 <= n[0] < self.width and 0 <= n[1] < self.height
                    row.append(n if inside and n not in blocked else (x, y))
                table[(x, y)] = tuple(row)
        return table

    @staticmethod
    def _bfs(goal, table):
        dist, queue = {goal: 0}, deque([goal])
        while queue:
            c = queue.popleft()
            for n in table[c]:
                if n not in dist:
                    dist[n] = dist[c] + 1
                    queue.append(n)
        return dist
