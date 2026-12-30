"""Train the agent with PPO on random fires.

    PYTHONPATH=build/python python3 python/train_agent.py --name first --fires 10000
    PYTHONPATH=build/python python3 python/train_agent.py --name one_fire --one-fire 1002 --fires 1000   (can it learn at all?)

Writes to results/agent/<name>/: best.pt and latest.pt (use as the strategy "agent:<path>" in compare_strategies.py), log.csv and
settings.json. Curves: tensorboard --logdir runs/agent
"""
import argparse
import csv
import json
import multiprocessing
import os
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np
import torch
from tensorboardX import SummaryWriter

import agent_facts
import agent_network
import agent_ppo
import compare_strategies
from fire_env import FireEnv

# Which fires are for what. Seeds 0-39 are the final test: never train or tune on them.
TUNING_SEEDS = range(1000, 1040)
FIRST_TRAINING_SEED = 10_000
DELAYS = (4.0, 8.0)          # hours; a training fire gets a random delay in this range
TEST_DELAYS = (4.0, 6.0, 8.0)


class PlayJob(NamedTuple):
    """One training fire for a worker process."""
    agent_path: str
    seed: int           # which fire
    delay_hours: float
    choice_seed: int    # for the agent's random choices
    settings: agent_ppo.Settings
    top_choices_first: int


def play(job: PlayJob) -> agent_ppo.FireRecord:
    """What a worker process does: load the newest network and play one fire with it."""
    network, fact_list = agent_network.load_agent(job.agent_path)
    random_numbers = torch.Generator().manual_seed(job.choice_seed)
    env = FireEnv()
    record = agent_ppo.play_fire(network, fact_list, env, job.seed, job.delay_hours, random_numbers, job.settings,
                                 job.top_choices_first)
    env.close()
    return record


def training_delay(seed: int) -> float:
    """The delay (h) of a training fire. It belongs to the seed, like the weather."""
    return random.Random(f"delay {seed}").uniform(*DELAYS)


def top_choices_first(seed: int, share: float, most: int) -> int:
    """How many decisions of a training fire start with the agent's top choice: 0 to `most` in a `share` of the fires, else 0."""
    rng = random.Random(f"top choices {seed}")
    return rng.randint(0, most) if rng.random() < share else 0


def test(workers: ProcessPoolExecutor, strategy: str, fires: list[tuple[int, float]], config_dir: str) -> dict[str, float]:
    """Run a strategy on fires (seed, delay) with the same code as compare_strategies.py. No learning."""
    jobs = [compare_strategies.Job(strategy, seed, delay, compare_strategies.MAP_PATH, config_dir) for seed, delay in fires]
    results = list(workers.map(compare_strategies.run_fire, jobs))
    return {"burned": sum(r.cells_burned for r in results) / len(results),
            "to come": sum(r.cells_to_come for r in results) / len(results),
            "stopped": sum(r.outcome == "stopped" for r in results), "lost": sum(r.outcome == "lost" for r in results)}


def write_log(path: str, row: dict[str, float]) -> None:
    """Add one line to log.csv, with the column names if the file is new."""
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def train(args: argparse.Namespace, workers: ProcessPoolExecutor, folder: str, config_dir: str) -> None:
    settings = agent_ppo.Settings()
    fact_list = agent_facts.FactList().without(set(args.without))
    tuning = [(args.one_fire, 6.0)] if args.one_fire is not None else [(seed, delay) for delay in TEST_DELAYS for seed in TUNING_SEEDS]
    for seed in sorted({seed for seed, _delay in tuning}):
        compare_strategies.write_fires(compare_strategies.MAP_PATH, range(seed, seed + 1), config_dir)
    # This first use of the workers also starts them, which has to happen before the graphics card is touched
    goal = test(workers, "finish_cell", tuning, config_dir)
    print(f"to beat, finish_cell on the {len(tuning)} tuning runs: {goal}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.start_from is None:
        network = agent_network.NETWORKS[args.network](len(fact_list.cell), len(fact_list.fire)).to(device)
    else:
        network, fact_list = agent_network.load_agent(args.start_from)   # keeps the facts it was trained with
        network.to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    with open(os.path.join(folder, "settings.json"), "w") as f:
        json.dump({**vars(args), **settings._asdict(), "cell_facts": fact_list.cell, "fire_facts": fact_list.fire}, f, indent=2)
    latest, best = os.path.join(folder, "latest.pt"), os.path.join(folder, "best.pt")
    agent_network.save_agent(latest, network, fact_list)
    curves = SummaryWriter(os.path.join("runs", "agent", args.name))

    updates = max(1, args.fires // args.fires_per_update)
    best_cost = float("inf")
    for n in range(1, updates + 1):
        started = time.perf_counter()
        first = (n - 1) * args.fires_per_update
        jobs = []
        for i in range(first, first + args.fires_per_update):
            # Each training run (--seed) gets its own fires
            seed = args.one_fire if args.one_fire is not None else FIRST_TRAINING_SEED + args.seed * 1_000_000 + i
            delay = 6.0 if args.one_fire is not None else training_delay(seed)
            jobs.append(PlayJob(latest, seed, delay, args.seed * 1_000_000 + i, settings,
                                top_choices_first(FIRST_TRAINING_SEED + args.seed * 1_000_000 + i, args.top_choice_share, args.top_choice_most)))
        records = list(workers.map(play, jobs))
        played = time.perf_counter()

        for group in optimizer.param_groups:   # smaller and smaller steps toward the end
            group["lr"] = settings.learning_rate * (1 - (n - 1) / updates)
        report = agent_ppo.update(network, optimizer, [r for r in records if len(r.actions)], settings, device)   # a fire can end before the learning starts
        agent_network.save_agent(latest, network, fact_list)
        report["burned in training"] = sum(r.info["cells_burned"] for r in records) / len(records)
        report["to come in training"] = sum(r.info["cells_to_come"] for r in records) / len(records)
        report["lost in training"] = sum(r.info["outcome"] == "lost" for r in records) / len(records)
        report["decisions per fire"] = sum(len(r.actions) for r in records) / len(records)
        report["seconds playing"] = played - started
        report["seconds learning"] = time.perf_counter() - played
        write_log(os.path.join(folder, "log.csv"), {"update": n, "fires": n * args.fires_per_update, **report})
        for name, value in report.items():
            curves.add_scalar(name.replace(" ", "_"), value, n * args.fires_per_update)
        print(f"update {n}/{updates}: burned {report['burned in training']:.1f}, entropy {report['entropy']:.2f}, "
              f"value explained {report['value explained']:.2f}, {report['seconds playing']:.0f} s + {report['seconds learning']:.0f} s", flush=True)

        if n % args.test_every == 0 or n == updates:
            score = test(workers, f"agent:{latest}", tuning, config_dir)
            for name, value in score.items():
                curves.add_scalar(f"tuning/{name}".replace(" ", "_"), value, n * args.fires_per_update)
                curves.add_scalar(f"tuning/{name}_finish_cell".replace(" ", "_"), goal[name], n * args.fires_per_update)
            write_log(os.path.join(folder, "tuning.csv"), {"update": n, "fires": n * args.fires_per_update, **score})
            print(f"  tuning runs: {score}   (finish_cell: {goal})", flush=True)
            cost = score["burned"] + score["to come"]   # the same as the reward: an unfinished fire is not a good result
            if cost < best_cost:
                best_cost = cost
                agent_network.save_agent(best, network, fact_list)
    curves.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="name of this run, for its output folder")
    parser.add_argument("--fires", type=int, default=10_000, help="training fires in total")
    parser.add_argument("--fires-per-update", type=int, default=28)
    parser.add_argument("--test-every", type=int, default=20, help="updates between tests on the tuning fires")
    parser.add_argument("--seed", type=int, default=0, help="another seed = another training run, with other fires")
    parser.add_argument("--without", nargs="*", default=[], help='facts to leave out, e.g. "cells behind" "cells forecast" "fire at edge"')
    parser.add_argument("--start-from", help="continue from this saved network (.pt), with its facts, instead of a new one")
    parser.add_argument("--top-choice-share", type=float, default=0.0, help="share of the training fires that start with the agent's top choices")
    parser.add_argument("--top-choice-most", type=int, default=100, help="in those fires, at most this many decisions (about 3 minutes each)")
    parser.add_argument("--network", default="CellNetwork", choices=list(agent_network.NETWORKS))
    parser.add_argument("--one-fire", type=int, help="train and test on only this fire (seed), with a delay of 6 h")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="fires played at the same time")
    args = parser.parse_args()

    folder = os.path.join("results", "agent", args.name)
    os.makedirs(folder)   # stops here if the name was used before, so no earlier run is overwritten
    # "fork" shares the loaded PyTorch between the workers. Without it, every one of them loads its own copy into memory.
    with (tempfile.TemporaryDirectory() as config_dir,
          ProcessPoolExecutor(args.workers, multiprocessing.get_context("fork"), torch.set_num_threads, (1,)) as workers):
        train(args, workers, folder, config_dir)


if __name__ == "__main__":
    main()
