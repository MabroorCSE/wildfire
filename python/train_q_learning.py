#!/usr/bin/env python3
import csv
import os
import random
import sys
import time
from collections import deque

from tensorboardX import SummaryWriter

import wildfire_env

CONFIG_PATH = "config/train_medium_wind_small.json"
# Average fire spread day in Ontario, early afternoon (Podur & Wotton 2011, Table 1). None = the map's own wind.
WEATHER = wildfire_env.Weather(temperature=22.5, relative_humidity=52.0, wind_speed_10m=12.8, wind_direction=None)
HORIZON = 72000.0   # s of sim time per episode; a step lasts until the aircraft is ready again
EPISODES = 1
LEARNING_RATE = 0.3
DISCOUNT_FACTOR = 0.9
EPSILON_START = 1.0 
EPSILON_END = 0.05
EPSILON_DECAY_EPISODES = 100
PERCENT_BUCKET_SIZE = 5.0
EXTINGUISH_BONUS = 0
CELLS_PER_DECISION = 1
ROLLING_AVERAGE_WINDOW = 10
POLICY = "never"
TARGETING = "front"   # "front": soonest cell still unburnt when the water lands; "burning": fastest burning cell (old)

ACTION_NONE = 0
ACTION_EXTINGUISH = 1
ACTIONS = [ACTION_NONE, ACTION_EXTINGUISH]
ACTION_NAMES = {ACTION_NONE: "none", ACTION_EXTINGUISH: "extinguish"}

RED = "\033[31m"
GREEN = "\033[32m"
RESET = "\033[0m"

RUN_ID = time.strftime("%Y%m%d-%H%M%S")
TENSORBOARD_DIR = f"runs/{RUN_ID}"
EXTINGUISH_LOG_PATH = f"logs/{RUN_ID}_extinguish_log.csv"


def colored(value: float, fmt: str = ".1f") -> str:
    color = GREEN if value >= 0 else RED
    return f"{color}{value:{fmt}}{RESET}"


def epsilon_for_episode(episode: int) -> float:
    progress = min(episode / EPSILON_DECAY_EPISODES, 1.0)
    return EPSILON_START + (EPSILON_END - EPSILON_START) * progress


def percent_to_bucket(percent_ignited: float) -> int:
    return min(int(percent_ignited // PERCENT_BUCKET_SIZE), 19)


def bucket_label(bucket: int) -> str:
    low = bucket * PERCENT_BUCKET_SIZE
    high = low + PERCENT_BUCKET_SIZE
    return f"{low:.0f}-{high:.0f}%"

def state_label(state: tuple) -> str:
    (bucket,) = state
    return bucket_label(bucket)

def make_state(bucket: int) -> tuple:
    return (bucket,)


def choose_action(q_table: dict, state: tuple, epsilon: float) -> int:
    if POLICY == "always":
        return ACTION_EXTINGUISH
    if POLICY == "never":
        return ACTION_NONE
    if random.random() < epsilon:
        return random.choice(ACTIONS)
    return max(ACTIONS, key=lambda action: q_table.get((state, action), 0.0))


def run_episode(env: wildfire_env.WildfireEnvironment, q_table: dict, epsilon: float, episode: int, extinguish_log: csv.writer) -> tuple[float, float]:
    percent_ignited = env.reset()
    bucket = percent_to_bucket(percent_ignited)
    state = make_state(bucket)
    total_reward = 0.0
    total_training_reward = 0.0

    done = False
    step = 0
    while not done:
        decision_time = env.time()
        action = choose_action(q_table, state, epsilon)

        target_cell_ids = []
        if action == ACTION_EXTINGUISH:
            target_cell_ids = env.front_targets() if TARGETING == "front" else env.top_dangerous_cells()

        percent_ignited, reward, done = env.step(target_cell_ids)

        next_bucket = percent_to_bucket(percent_ignited)
        next_state = make_state(next_bucket)

        training_reward = reward + EXTINGUISH_BONUS * len(target_cell_ids)

        best_next_value = max(q_table.get((next_state, next_action), 0.0) for next_action in ACTIONS)
        current_value = q_table.get((state, action), 0.0)
        q_table[(state, action)] = current_value + LEARNING_RATE * (training_reward + DISCOUNT_FACTOR * best_next_value - current_value)

        extinguish_log.writerow([episode, step, f"{decision_time:.1f}", f"{percent_ignited:.4f}", ACTION_NAMES[action], ";".join(target_cell_ids), reward, training_reward])

        state = next_state
        step += 1
        total_reward += reward
        total_training_reward += training_reward

    return total_reward, total_training_reward


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else CONFIG_PATH
    env = wildfire_env.WildfireEnvironment(config_path, HORIZON, CELLS_PER_DECISION, weather=WEATHER)
    q_table = {}

    os.makedirs("logs", exist_ok=True)
    tensorboard_writer = SummaryWriter(TENSORBOARD_DIR)
    recent_rewards = deque(maxlen=ROLLING_AVERAGE_WINDOW)

    with open(EXTINGUISH_LOG_PATH, "w", newline="") as log_file:
        extinguish_log = csv.writer(log_file)
        extinguish_log.writerow(["episode", "step", "decision_time", "percent_ignited", "action", "target_cell_ids", "reward", "training_reward"])

        for episode in range(EPISODES):
            epsilon = epsilon_for_episode(episode)
            total_reward, total_training_reward = run_episode(env, q_table, epsilon, episode, extinguish_log)
            print(f"episode {episode}: epsilon={epsilon:.2f} reward={colored(total_reward)} training_reward={colored(total_training_reward)}")

            recent_rewards.append(total_reward)
            rolling_average_reward = sum(recent_rewards) / len(recent_rewards)

            tensorboard_writer.add_scalar("episode/reward", total_reward, episode)
            tensorboard_writer.add_scalar("episode/reward_rolling_average", rolling_average_reward, episode)
            tensorboard_writer.add_scalar("episode/training_reward", total_training_reward, episode)
            tensorboard_writer.add_scalar("episode/discover", epsilon, episode)
            for state in sorted({state for state, _action in q_table}):
                tensorboard_writer.add_scalar(f"q_none/{state_label(state)}", q_table.get((state, ACTION_NONE), 0.0), episode)
                tensorboard_writer.add_scalar(f"q_extinguish/{state_label(state)}", q_table.get((state, ACTION_EXTINGUISH), 0.0), episode)

    env.close()
    tensorboard_writer.close()

    print("\nlearned Q-table (% of grid on fire: Q[none], Q[extinguish])")
    for state in sorted({state for state, _action in q_table}):
        none_value = colored(q_table.get((state, ACTION_NONE), 0.0), '.2f')
        extinguish_value = colored(q_table.get((state, ACTION_EXTINGUISH), 0.0), '.2f')
        print(f"  {state_label(state)}: {none_value}, {extinguish_value}")

    print(f"\nTensorBoard logs: {TENSORBOARD_DIR}")
    print(f"Extinguish log: {EXTINGUISH_LOG_PATH}")


if __name__ == "__main__":
    main()
