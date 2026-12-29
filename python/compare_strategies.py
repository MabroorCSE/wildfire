"""Compare strategies on the same random fires, at several delays before the helicopter's first order.

    PYTHONPATH=build/python python3 python/compare_strategies.py always_front finish_cell ahead:2 ahead_time:2

Strategy names: see get_strategy() in strategies.py. Prints one table and writes one row per simulated fire to --out.
"""
import argparse
import csv
import os
import random
import tempfile
from multiprocessing import Pool
from typing import NamedTuple

import random_fires
import strategies
import wildfire_env

MAP_PATH = "config/train_medium_wind_small.json"
HORIZON = 72000.0   # s of sim time per fire (20 h)


class Job(NamedTuple):
    """One fire to simulate."""
    strategy: str      # a name that strategies.get_strategy() knows
    seed: int          # which random fire
    delay_hours: float
    map_path: str
    config_dir: str    # where the map of each fire is written


class Result(NamedTuple):
    strategy: str
    delay_hours: float
    seed: int
    outcome: str              # "stopped", "lost" or "burning" at the horizon
    outcome_on_arrival: str   # the same, when the helicopter becomes available
    cells_burned: int
    drops: int
    cells_to_come: int        # cells the fire would burn in the 20 h after the horizon with no more drops (still_to_burn)


def fire_config_path(config_dir: str, seed: int) -> str:
    return os.path.join(config_dir, f"fire_{seed}.json")


def write_fires(map_path: str, seeds: range, config_dir: str, later_fires: int = 0) -> None:
    """One map file per seed, with the start cell and the `later_fires` later fires that the seed gives."""
    cells = random_fires.load_cells(map_path)
    for seed in seeds:
        start_cells = random_fires.pick_start_cells(random.Random(seed), cells, 1)
        later = random_fires.pick_later_fires(seed, cells, start_cells, later_fires)
        random_fires.write_fire_config(map_path, start_cells, fire_config_path(config_dir, seed), later)


def weather_of_fire(cells: dict[str, dict], seed: int) -> wildfire_env.Weather:
    """The weather that belongs to a seed: drawn after the start cell, from the same random numbers."""
    rng = random.Random(seed)
    random_fires.pick_start_cells(rng, cells, 1)
    return wildfire_env.Weather(**random_fires.random_weather(rng))


def still_to_burn(env: wildfire_env.WildfireEnvironment) -> set[str]:
    """The cells the fire is forecast to burn within AFTER_END (20 h) from now if no more water is dropped. For the end of a run."""
    return {cell.cell_id for cell in env.forecast_ahead(strategies.NO_STEP_LIMIT, env.time() + wildfire_env.AFTER_END)}


def run_fire(job: Job) -> Result:
    """Simulate one fire from start to horizon with one strategy."""
    cells = random_fires.load_cells(job.map_path)
    env = wildfire_env.WildfireEnvironment(
        fire_config_path(job.config_dir, job.seed), HORIZON,
        cells_per_decision=len(cells) + 1,   # front_targets() then lists every reachable cell, as strategies.py needs
        weather=weather_of_fire(cells, job.seed), first_order_delay=job.delay_hours * 3600.0)
    strategy = strategies.get_strategy(job.strategy)

    env.reset()
    outcome_on_arrival = env.outcome()
    last_target = None
    drops = 0
    done = False
    while not done:
        target = strategy(env, last_target)
        _percent, _reward, done = env.step([] if target is None else [target])
        if target is not None:
            last_target = target
            drops += 1
    result = Result(job.strategy, job.delay_hours, job.seed, env.outcome(), outcome_on_arrival, len(env.ignited_cells()), drops,
                    len(still_to_burn(env)))
    env.close()
    return result


def print_table(results: list[Result], fires: int) -> None:
    """One row per strategy and delay. Cells burned is the main score (it is the agent's reward), so it comes first."""
    print(f"{'strategy':<14}{'delay (h)':>10}{'mean cells burned':>19}{'mean to come':>14}{'stopped':>9}{'lost':>6}{'burning':>9}{'lost on arrival':>17}{'drops':>7}   (of {fires} fires)")
    for strategy, delay in dict.fromkeys((r.strategy, r.delay_hours) for r in results):
        group = [r for r in results if (r.strategy, r.delay_hours) == (strategy, delay)]
        count = lambda outcome: sum(r.outcome == outcome for r in group)
        on_arrival = sum(r.outcome_on_arrival == "lost" for r in group)
        mean_cells = sum(r.cells_burned for r in group) / len(group)
        mean_to_come = sum(r.cells_to_come for r in group) / len(group)
        print(f"{strategy:<14}{delay:>10g}{mean_cells:>19.1f}{mean_to_come:>14.1f}{count('stopped'):>9}{count('lost'):>6}{count('burning'):>9}{on_arrival:>17}{sum(r.drops for r in group):>7}")


def write_csv(results: list[Result], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(Result._fields)
        writer.writerows(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("strategies", nargs="+", help="e.g. always_front, finish_cell, ahead:3, ahead_time:2")
    parser.add_argument("--delays", type=float, nargs="+", default=[2, 4, 6, 8, 10, 12], help="hours before the first order")
    parser.add_argument("--fires", type=int, default=20, help="number of random fires, one per seed")
    parser.add_argument("--first-seed", type=int, default=0, help="seed of the first fire; e.g. 20 gives 20 fires that seeds 0-19 did not")
    parser.add_argument("--later-fires", type=int, default=0, help="extra fires per seed that start after t = 0")
    parser.add_argument("--map", default=MAP_PATH)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="fires simulated at the same time")
    parser.add_argument("--out", default="results/compare_strategies.csv")
    args = parser.parse_args()

    for name in args.strategies:
        strategies.get_strategy(name)   # stops here if a name is wrong, not halfway through the runs
    seeds = range(args.first_seed, args.first_seed + args.fires)
    with tempfile.TemporaryDirectory() as config_dir:
        write_fires(args.map, seeds, config_dir, args.later_fires)
        jobs = [Job(strategy, seed, delay, args.map, config_dir) for strategy in args.strategies for delay in args.delays for seed in seeds]
        with Pool(args.workers) as pool:
            results = pool.map(run_fire, jobs, chunksize=1)

    print_table(results, args.fires)
    write_csv(results, args.out)
    print(f"\nOne row per fire: {args.out}")


if __name__ == "__main__":
    main()
