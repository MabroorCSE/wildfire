"""Draw a final test with one dot per run: cells burned by the agent against cells burned by each hand-written rule.

    python3 python/draw_results.py results/final_test_2_2026-12-30.csv --agents nowet

Writes figures/agent_against_rules.png and .pdf. Below the diagonal = the agent burned less. The agent's value is the mean of its
training seeds. The colour says whether the rule stopped that fire.
"""
import argparse
import csv
import os
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")   # draw to files, without a window
import matplotlib.pyplot as plt

STOPPED, NOT_STOPPED, ON_ARRIVAL = "#257de0", "#f47230", "#8a8a86"
INK, SOFT_INK = "#191919", "#666666"
RULES = {"finish_cell": "Finish the cell", "most_behind": "Most behind"}

Fire = tuple[int, float]   # (seed, delay in hours): one run


class Score(NamedTuple):
    burned: int
    outcome: str
    lost_on_arrival: bool   # the fire had reached the map edge before the helicopter came


def read_scores(path: str) -> dict[str, dict[Fire, Score]]:
    """Every strategy's score on every run, from a file of compare_strategies.py."""
    scores: dict[str, dict[Fire, Score]] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            fire = (int(row["seed"]), float(row["delay_hours"]))
            scores.setdefault(row["strategy"], {})[fire] = Score(int(row["cells_burned"]), row["outcome"], row["outcome_on_arrival"] == "lost")
    return scores


def mean_burned(runs: list[dict[Fire, Score]]) -> dict[Fire, float]:
    """The mean over training seeds, for every run."""
    return {fire: sum(run[fire].burned for run in runs) / len(runs) for fire in runs[0]}


def draw_panel(ax: plt.Axes, rule: dict[Fire, Score], agent: dict[Fire, float], rule_name: str, limit: float) -> None:
    """One rule against the agent."""
    ax.plot([0, limit], [0, limit], color="#bdbdb8", lw=1, zorder=1)
    ax.text(limit * 0.70, limit * 0.735, "same result", rotation=45, rotation_mode="anchor", fontsize=8, color=SOFT_INK, ha="center")
    arrived_late = [fire for fire in rule if rule[fire].lost_on_arrival]
    others = [fire for fire in rule if not rule[fire].lost_on_arrival]
    groups = [(f"{rule_name} stopped it", STOPPED, "o", [f for f in others if rule[f].outcome == "stopped"]),
              (f"{rule_name} did not", NOT_STOPPED, "^", [f for f in others if rule[f].outcome != "stopped"]),
              ("Lost before arrival", ON_ARRIVAL, "s", arrived_late)]
    for label, color, marker, fires in groups:
        ax.scatter([rule[f].burned for f in fires], [agent[f] for f in fires], s=34, color=color, marker=marker, edgecolors="white",
                   linewidths=0.7, clip_on=False, label=f"{label} ({len(fires)})", zorder=2)
    ticks = range(0, int(limit) + 1, 200)
    ax.set(xlim=(0, limit), ylim=(0, limit), xticks=ticks, yticks=ticks, aspect="equal")
    ax.set_xlabel(f"Cells burned, {rule_name.lower()}", fontsize=9, color=INK)
    ax.legend(loc="upper left", fontsize=8, frameon=False, handletextpad=0.2)
    ax.grid(color="#ebebe8", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors=SOFT_INK, length=0)
    for side, line in ax.spines.items():
        line.set_visible(side in ("left", "bottom"))
        line.set_color("#c8c8c4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="a csv file written by compare_strategies.py")
    parser.add_argument("--agents", required=True, help="text in the names of the agents to average, e.g. nowet")
    parser.add_argument("--out", default="figures/agent_against_rules", help="path without its ending")
    args = parser.parse_args()

    scores = read_scores(args.results)
    seeds = [runs for name, runs in scores.items() if name.startswith("agent:") and args.agents in name]
    if not seeds:
        parser.error(f"no agent with {args.agents!r} in its name in {args.results}")
    agent = mean_burned(seeds)
    limit = 50 * (max(score.burned for rule in RULES for score in scores[rule].values()) // 50 + 1)
    fig, axes = plt.subplots(1, len(RULES), figsize=(7.4, 3.9), sharey=True, layout="constrained")
    for ax, (rule, rule_name) in zip(axes, RULES.items()):
        draw_panel(ax, scores[rule], agent, rule_name, limit)
        better = sum(agent[f] < scores[rule][f].burned for f in agent)
        same = sum(agent[f] == scores[rule][f].burned for f in agent)
        print(f"{rule_name}: agent (mean of {len(seeds)} seeds) better in {better}, same in {same}, worse in {len(agent) - better - same} of {len(agent)} runs")
    axes[0].set_ylabel("Cells burned, agent", fontsize=9, color=INK)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ending in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ending}", dpi=300)


if __name__ == "__main__":
    main()
