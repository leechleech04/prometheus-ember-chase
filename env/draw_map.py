"""맵 그림을 그린다. 실행: python -m env.draw_map   -> docs/map.png"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from env.grid import Grid, load_config

STYLE = {
    "start": ("#257de0", "S", "S  Player start"),
    "beacon": ("#f47230", "B", "B  Beacon"),
    "rock": ("#c9c4bb", "R", "R  Rock (eagle can cross)"),
    "pillar": ("#4a4a4a", "P", "P  Pillar (blocks both)"),
    "eagle": ("#eaf3fe", "", "Possible eagle start"),
}


def main():
    grid = Grid(load_config())
    kinds = {c: "eagle" for c in grid.eagle_starts}
    kinds |= {c: "rock" for c in grid.rocks} | {c: "pillar" for c in grid.pillars}
    kinds |= {c: "beacon" for c in grid.beacons} | {grid.start: "start"}
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150)
    for y in range(grid.height):
        for x in range(grid.width):
            color, letter = "white", ""
            if (x, y) in kinds:
                color, letter, _ = STYLE[kinds[(x, y)]]
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="#d9d9d9"))
            ink = "#1f1f1f" if letter == "R" else "white"
            ax.text(x, y, letter, ha="center", va="center", color=ink, weight="bold")
    ax.set(xlim=(-0.5, grid.width - 0.5), ylim=(grid.height - 0.5, -0.5), aspect="equal",
           xticks=range(grid.width), yticks=range(grid.height), xlabel="x")
    ax.set_ylabel("y", rotation=0)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(facecolor=c, edgecolor="#bdbdbd", label=t) for c, _, t in STYLE.values()],
              frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig("docs/map.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
