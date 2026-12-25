"""Q러닝용 상태 변환."""
from env.grid import load_config

_cfg = load_config()["tabular"]
TIME_BIN_TICKS, TIME_BINS = _cfg["time_bin_ticks"], _cfg["time_bins"]
SHAPE = (11, 11, 11, 11, TIME_BINS)  # Q 표는 np.zeros(SHAPE + (5,))


def tabular_state(info):
    """(독수리 x, 독수리 y, 주인공 x, 주인공 y, 남은 시간 구간 0~4)"""
    time_bin = min(info["ticks_left"] // TIME_BIN_TICKS, TIME_BINS - 1)
    return (*info["eagle_xy"], *info["player_xy"], time_bin)
