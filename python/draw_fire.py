"""Draw how strategies fight the same random fire: a figure for the paper, and an animation if asked.

    PYTHONPATH=build/python python3 python/draw_fire.py --seed 2022 --delay 6 --animate \
        --strategies agent:results/agent/nowet_seed0/best.pt finish_cell --names "Agent" "Finish the cell"

Writes figures/fire_<seed>_<delay>h.png and .pdf (one row per strategy, time from left to right), and .gif with --animate.
A dot is a cell that got water; the more drops, the bigger. The flights are not drawn: the refill point is off the map.
"""
import argparse
import os
import tempfile
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")   # draw to files, without a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import compare_strategies
import random_fires
import strategies
import wildfire_env

HOUR = 3600.0
UNBURNED, BURNED_BEFORE, BURNED_AFTER = 0, 1, 2
LAND, BEFORE, AFTER, WATER = "#efefec", "#8a8a86", "#f47230", "#257de0"
INK, SOFT_INK = "#191919", "#666666"


class Moment(NamedTuple):
    """The fire when the helicopter was ready for its next order."""
    time: float            # s since the first ignition
    burned: frozenset[str]
    target: str | None     # the cell it was then sent to; None = no order


class Run(NamedTuple):
    moments: list[Moment]  # the last one is the end of the run
    outcome: str           # "stopped", "lost" or "burning"


def record_run(strategy_name: str, seed: int, delay_hours: float) -> Run:
    """Simulate one fire, as compare_strategies.run_fire does, and remember every decision."""
    cells = random_fires.load_cells(compare_strategies.MAP_PATH)
    strategy = strategies.get_strategy(strategy_name)
    with tempfile.TemporaryDirectory() as config_dir:
        compare_strategies.write_fires(compare_strategies.MAP_PATH, range(seed, seed + 1), config_dir)
        env = wildfire_env.WildfireEnvironment(
            compare_strategies.fire_config_path(config_dir, seed), compare_strategies.HORIZON, cells_per_decision=len(cells) + 1,
            weather=compare_strategies.weather_of_fire(cells, seed), first_order_delay=delay_hours * HOUR)
        moments, last_target, over = [], None, False
        while not over:
            target = strategy(env, last_target)
            moments.append(Moment(env.time(), frozenset(env.ignited_cells()), target))
            last_target = target or last_target
            _percent, _reward, over = env.step([target] if target else [])
        moments.append(Moment(env.time(), frozenset(env.ignited_cells()), None))
        run = Run(moments, env.outcome())
        env.close()
    return run


def cell_position(cell_id: str) -> tuple[int, int]:
    """(x, y) in metres. Ids look like "500000_5001500"."""
    x, y = cell_id.split("_")
    return int(x), int(y)


def moment_at(run: Run, time: float) -> Moment:
    """The last recorded moment that is not after `time`."""
    return [m for m in run.moments if m.time <= time + 1][-1]


def drops_until(run: Run, time: float) -> dict[str, int]:
    """How many drops each cell was sent before `time`."""
    counts: dict[str, int] = {}
    for moment in run.moments:
        if moment.target and moment.time < time:
            counts[moment.target] = counts.get(moment.target, 0) + 1
    return counts


def draw_map(ax: plt.Axes, run: Run, time: float, cell_ids: list[str]) -> None:
    """One map: what burned before the helicopter came, what burned after, and where the water went."""
    positions = np.array([cell_position(c) for c in cell_ids])
    left, bottom = positions.min(axis=0)
    size = int(np.diff(np.unique(positions[:, 0])).min())   # cell width in metres
    width, height = (positions.max(axis=0) - (left, bottom)) // size + 1
    burned_now, burned_first = moment_at(run, time).burned, run.moments[0].burned
    grid = np.full((height, width), UNBURNED)
    for cell_id in burned_now:
        x, y = cell_position(cell_id)
        grid[(y - bottom) // size, (x - left) // size] = BURNED_BEFORE if cell_id in burned_first else BURNED_AFTER
    ax.clear()
    ax.imshow(grid, origin="lower", cmap=ListedColormap([LAND, BEFORE, AFTER]), vmin=0, vmax=2, interpolation="nearest")
    drops = drops_until(run, time)
    if drops:
        columns, rows = zip(*(((x - left) // size, (y - bottom) // size) for x, y in map(cell_position, drops)))
        ax.scatter(columns, rows, s=[9 + 2.0 * min(n, 12) for n in drops.values()], color=WATER, edgecolors="white", linewidths=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#d0d0cc")
    ax.set_xlabel(f"{len(burned_now)} cells burned, {sum(drops.values())} drops", fontsize=8, color=SOFT_INK)


def draw_wind(ax: plt.Axes, degrees_from: float) -> None:
    """An arrow in the corner of a map, pointing where the wind blows to."""
    angle = np.radians(degrees_from + 180)
    dx, dy = 0.07 * np.sin(angle), 0.07 * np.cos(angle)
    ax.annotate("", xy=(0.1 + dx, 0.88 + dy), xytext=(0.1 - dx, 0.88 - dy), xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.2})
    ax.text(0.16, 0.88, "wind", transform=ax.transAxes, fontsize=8, color=INK, va="center")


def legend_marks() -> list:
    return [Patch(color=BEFORE, label="Burned before the helicopter arrived"), Patch(color=AFTER, label="Burned after"),
            Line2D([], [], ls="", marker="o", color=WATER, markeredgecolor="white", ms=6, label="Water dropped (bigger = more drops)")]


def wind_from(cell_ids: dict[str, dict]) -> float:
    """The map's wind direction (degrees it comes from). Every cell has the same."""
    return next(iter(cell_ids.values()))["state"]["windDirection"]


def draw_figure(runs: list[Run], names: list[str], hours: list[float], path: str) -> None:
    """One row per strategy, one column per time (hours after the helicopter arrived)."""
    cells = random_fires.load_cells(compare_strategies.MAP_PATH)
    fig, axes = plt.subplots(len(runs), len(hours), figsize=(2.05 * len(hours), 2.35 * len(runs) + 0.5), squeeze=False, layout="constrained")
    for run, name, row in zip(runs, names, axes):
        for hour, ax in zip(hours, row):
            draw_map(ax, run, run.moments[0].time + hour * HOUR, list(cells))
        row[0].set_ylabel(f"{name}\n({run.outcome})", fontsize=9, color=INK)
    for hour, ax in zip(hours, axes[0]):
        ax.set_title("Helicopter arrives" if hour == 0 else f"{hour:g} h later", fontsize=9, color=INK)
    draw_wind(axes[0][0], wind_from(cells))
    fig.legend(handles=legend_marks(), loc="outside lower center", ncols=3, fontsize=8, frameon=False)
    for ending in ("png", "pdf"):
        fig.savefig(f"{path}.{ending}", dpi=300)
    plt.close(fig)


def draw_animation(runs: list[Run], names: list[str], path: str, minutes_per_frame: float = 10) -> None:
    """The same maps side by side, from the helicopter's arrival to the end of the run."""
    cells = random_fires.load_cells(compare_strategies.MAP_PATH)
    start, end = runs[0].moments[0].time, compare_strategies.HORIZON
    times = np.append(np.arange(start, end, minutes_per_frame * 60), end)
    fig, axes = plt.subplots(1, len(runs), figsize=(4 * len(runs), 4.9), squeeze=False, layout="constrained")
    fig.legend(handles=legend_marks(), loc="outside lower center", ncols=3, fontsize=8, frameon=False)

    def draw_frame(time: float) -> None:
        for run, name, ax in zip(runs, names, axes[0]):
            draw_map(ax, run, time, list(cells))
            ax.set_title(name, fontsize=11, color=INK)
        draw_wind(axes[0][0], wind_from(cells))
        fig.suptitle(f"{(time - start) / HOUR:.1f} h after the helicopter arrived", fontsize=10, color=SOFT_INK)

    FuncAnimation(fig, draw_frame, frames=times, init_func=lambda: None).save(f"{path}.gif", writer=PillowWriter(fps=8), dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="which random fire")
    parser.add_argument("--delay", type=float, default=6.0, help="hours before the helicopter arrives")
    parser.add_argument("--strategies", nargs="+", required=True, help="names as in compare_strategies.py")
    parser.add_argument("--names", nargs="+", help="what to call them in the figure")
    parser.add_argument("--hours", type=float, nargs="+", default=[0, 2, 6, 14], help="times to draw, in hours after the arrival")
    parser.add_argument("--animate", action="store_true", help="also make the .gif")
    parser.add_argument("--folder", default="figures")
    args = parser.parse_args()
    names = args.names or args.strategies
    if len(names) != len(args.strategies):
        parser.error("give one name per strategy")

    os.makedirs(args.folder, exist_ok=True)
    runs = [record_run(strategy, args.seed, args.delay) for strategy in args.strategies]
    for name, run in zip(names, runs):
        print(f"{name}: {len(run.moments[-1].burned)} cells burned, {run.outcome}")
    path = os.path.join(args.folder, f"fire_{args.seed}_{args.delay:g}h")
    draw_figure(runs, names, args.hours, path)
    if args.animate:
        draw_animation(runs, names, path)


if __name__ == "__main__":
    main()
