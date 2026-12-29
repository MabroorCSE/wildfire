"""A trained agent as a strategy, so compare_strategies.py can run it next to the hand-written ones: "agent:<path to its .pt file>"."""
import torch

import agent_network
import fire_env
import strategies
import wildfire_env


def agent(path: str) -> strategies.Strategy:
    """Always takes the agent's highest-scored choice. (In training it picks at random by its chances, to explore.)"""
    torch.set_num_threads(1)   # many fires run at once, one per processor core
    network, fact_list = agent_network.load_agent(path)
    if network.uses_links:
        raise NotImplementedError("a strategy is not given the map yet, so it cannot make the neighbour links a GNN needs")

    def choose(env: wildfire_env.WildfireEnvironment, last_target: str | None) -> str | None:
        facts = env.facts(fire_env.MAX_STEPS)
        with torch.no_grad():
            scores, _value = network(agent_network.make_batch([agent_network.see(facts, fact_list, None)]))
        choice = int(scores[0].argmax())
        return facts.cells[choice].cell_id if choice < len(facts.cells) else None   # the last one is "wait"

    return choose
