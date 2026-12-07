"""% of the map burned over time, rebuilt from a fire log written by bin/wildfire.

Replaces the old *_avg.csv, which came from the RL side's fixed 1800 s samples (the RL side is now event-driven).
One row per ignition, so the curve is exact.

Usage: python3 scripts/burned_curve.py <fire_log.csv> <config.json>   -> writes <fire_log>_burned.csv
"""
import csv
import json
import sys


def count_cells(config_path: str) -> int:
    with open(config_path) as f:
        cells = json.load(f)["cells"]
    return sum(1 for cell_id in cells if cell_id != "default")


def first_ignitions(log_path: str) -> list[float]:
    """Sim time (s) of each cell's first ignition, sorted."""
    ignited_at = {}
    with open(log_path) as f:
        for row in csv.DictReader(f):
            cell_id = f"{row['x']}_{row['y']}"
            if row["ignited"] == "1" and cell_id not in ignited_at:
                ignited_at[cell_id] = float(row["ignitionTime"])
    return sorted(ignited_at.values())


def write_curve(times: list[float], total_cells: int, out_path: str) -> None:
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["simtime", "cellsIgnited", "percentCellsIgnited"])
        for count, time in enumerate(times, start=1):
            writer.writerow([f"{time:.1f}", count, f"{100.0 * count / total_cells:.4f}"])


def main() -> None:
    log_path, config_path = sys.argv[1], sys.argv[2]
    out_path = log_path.rsplit(".", 1)[0] + "_burned.csv"
    times = first_ignitions(log_path)
    write_curve(times, count_cells(config_path), out_path)
    print(f"{len(times)} cells ignited; curve written to {out_path}")


if __name__ == "__main__":
    main()
