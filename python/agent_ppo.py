"""PPO: play fires with the network, then make the choices that turned out better than expected more likely.

It works with any network that follows the rules in agent_network.py. train_agent.py runs it.
"""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

import agent_network
from agent_facts import FactList
from agent_network import Decision
from fire_env import FireEnv


class Settings(NamedTuple):
    """The usual PPO values, except future_weight."""
    learning_rate: float = 3e-4
    future_weight: float = 1.0      # gamma. 1 = a cell that burns late costs as much as one that burns now, as in our score
    trace: float = 0.95             # lambda: how far ahead to look at what really happened before trusting the value estimate
    clip: float = 0.2               # how much one update may change the chance of a choice (20 %)
    rounds: int = 4                 # how often each batch of fires is reused
    minibatch: int = 512            # decisions per learning step
    value_weight: float = 0.5
    exploration: float = 0.01       # entropy bonus: keeps the choices varied
    largest_step: float = 0.5       # limit on the size of the gradient
    stop_at_change: float = 0.03    # stop reusing a batch once the choices have changed this much (KL divergence)
    reward_scale: float = 0.01      # 100 cells burned = -1, so that the value estimates are small numbers


class FireRecord(NamedTuple):
    """One whole fire, as played: one entry per decision in every list."""
    decisions: list[Decision]
    actions: np.ndarray     # as in FireEnv.step: a cell's row, or the number of cells to wait
    log_chances: np.ndarray   # log of the chance the network gave to the action it took
    values: np.ndarray      # what the network expected from there on (scaled reward)
    rewards: np.ndarray     # scaled
    info: dict              # FireEnv's report at the end


def play_fire(network: nn.Module, fact_list: FactList, env: FireEnv, seed: int, delay_hours: float,
              random_numbers: torch.Generator, settings: Settings, top_choices_first: int = 0) -> FireRecord:
    """Play one fire to the end, picking at random according to the chances the network gives.

    For the first `top_choices_first` decisions it takes its top choice instead, as in a test. Those are not in the record, so
    they are not learned from; what follows is. That way it also learns to get out of the places its top choices lead to.
    """
    neighbour_ids = {cell_id: list(cell["neighborhood"]) for cell_id, cell in env.cells.items()} if network.uses_links else None
    decisions, actions, log_chances, values, rewards = [], [], [], [], []
    facts, info = env.reset(seed=seed, delay_hours=delay_hours)
    for _ in range(top_choices_first):
        if facts is None:
            break
        with torch.no_grad():
            scores, _value = network(agent_network.make_batch([agent_network.see(facts, fact_list, neighbour_ids)]))
        facts, _reward, _terminated, _truncated, info = env.step(int(scores[0].argmax()))
    while facts is not None:
        decision = agent_network.see(facts, fact_list, neighbour_ids)
        with torch.no_grad():
            scores, value = network(agent_network.make_batch([decision]))
        chances = torch.log_softmax(scores[0], dim=0)
        action = int(torch.multinomial(chances.exp(), 1, generator=random_numbers))   # one decision: the last column is "wait"
        facts, reward, _terminated, _truncated, info = env.step(action)
        decisions.append(decision)
        actions.append(action)
        log_chances.append(float(chances[action]))
        values.append(float(value[0]))
        rewards.append(reward * settings.reward_scale)
    return FireRecord(decisions, np.array(actions), np.array(log_chances, np.float32), np.array(values, np.float32),
                      np.array(rewards, np.float32), info)


def advantages(rewards: np.ndarray, values: np.ndarray, settings: Settings) -> np.ndarray:
    """How much better each choice turned out than the network expected (GAE). Nothing burns after the last decision's reward."""
    result = np.zeros_like(rewards)
    next_value = 0.0
    next_advantage = 0.0
    for i in reversed(range(len(rewards))):
        surprise = rewards[i] + settings.future_weight * next_value - values[i]
        next_advantage = surprise + settings.future_weight * settings.trace * next_advantage
        next_value = values[i]
        result[i] = next_advantage
    return result


def update(network: nn.Module, optimizer: torch.optim.Optimizer, records: list[FireRecord], settings: Settings,
           device: str) -> dict[str, float]:
    """One PPO update from a batch of fires. Returns numbers to watch the training with."""
    decisions = [decision for record in records for decision in record.decisions]
    actions = np.concatenate([record.actions for record in records])
    waits = actions == np.array([len(decision.cells) for decision in decisions])
    old_log_chances = torch.from_numpy(np.concatenate([record.log_chances for record in records])).to(device)
    better = np.concatenate([advantages(record.rewards, record.values, settings) for record in records])
    expected = np.concatenate([record.values for record in records])
    targets = torch.from_numpy(better + expected).to(device)   # what the value estimates should have been
    better_scaled = torch.from_numpy((better - better.mean()) / (better.std() + 1e-8)).to(device)

    sums = {"policy loss": 0.0, "value loss": 0.0, "entropy": 0.0, "change": 0.0, "clipped": 0.0}
    steps = 0
    for _ in range(settings.rounds):
        change_this_round = []
        for rows in np.array_split(np.random.permutation(len(decisions)), max(1, len(decisions) // settings.minibatch)):
            scores, values = network(agent_network.make_batch([decisions[i] for i in rows], device))
            # "Wait" is the last column, wherever that is in this batch
            columns = torch.from_numpy(np.where(waits[rows], scores.shape[1] - 1, actions[rows])).to(device)
            log_chances = torch.log_softmax(scores, dim=1)
            log_ratio = log_chances.gather(1, columns.unsqueeze(1)).squeeze(1) - old_log_chances[rows]
            ratio = log_ratio.exp()   # new chance / old chance of the action taken
            gain = better_scaled[rows]
            policy_loss = -torch.min(ratio * gain, ratio.clamp(1 - settings.clip, 1 + settings.clip) * gain).mean()
            value_loss = (values - targets[rows]).pow(2).mean()
            # 0 instead of -infinity for the columns without a cell: their chance is 0, and 0 x infinity is not a number
            entropy = -(log_chances.exp() * log_chances.masked_fill(scores == -torch.inf, 0.0)).sum(dim=1).mean()

            loss = policy_loss + settings.value_weight * value_loss - settings.exploration * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), settings.largest_step)
            optimizer.step()

            with torch.no_grad():
                change = float((ratio - 1 - log_ratio).mean())
                clipped = float(((ratio - 1).abs() > settings.clip).float().mean())
            change_this_round.append(change)
            for name, value in (("policy loss", policy_loss.detach()), ("value loss", value_loss.detach()), ("entropy", entropy.detach()),
                                ("change", change), ("clipped", clipped)):
                sums[name] += float(value)
            steps += 1
        if np.mean(change_this_round) > settings.stop_at_change:
            break
    report = {name: total / steps for name, total in sums.items()}
    # 1 = the network foresees perfectly how each fire goes, 0 = no better than always guessing the average
    report["value explained"] = float(1 - np.var(better) / (np.var(better + expected) + 1e-8))
    report["learning steps"] = steps
    return report
