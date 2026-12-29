"""The network that decides: it scores every cell the helicopter can choose, plus waiting, and estimates how the fire will go.

Any network class works as long as its forward() takes a Batch and returns (scores, values) as described in CellNetwork.forward,
and it says in uses_links whether it needs the links. The training code only uses that and never looks inside. To add one (a
GNN), write the class and list it in NETWORKS.
"""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

import wildfire_env
from agent_facts import FactList


class Decision(NamedTuple):
    """What the network sees at one decision."""
    cells: np.ndarray   # one row per cell, one column per fact (FactList.to_numbers)
    fire: np.ndarray    # one number per fact of the whole fire
    links: np.ndarray   # 2 rows: cell links[0, k] and cell links[1, k] are neighbours (row numbers in `cells`)


class Batch(NamedTuple):
    """Several decisions put together, so the network can do them in one go. All their cells are in one long table."""
    cells: torch.Tensor     # (all cells, cell facts)
    fire: torch.Tensor      # (decisions, fire facts)
    links: torch.Tensor     # (2, all links), row numbers in the long table
    decision: torch.Tensor  # (all cells), which decision each cell belongs to


def neighbour_links(cell_ids: list[str], neighbour_ids: dict[str, list[str]]) -> np.ndarray:
    """The links between the cells of one decision, each one in both directions. `neighbour_ids`: cell id -> ids of its neighbours
    (the maps list a cell as its own neighbour too; that is left out)."""
    row = {cell_id: i for i, cell_id in enumerate(cell_ids)}
    pairs = [(i, row[n]) for cell_id, i in row.items() for n in neighbour_ids[cell_id] if n in row and n != cell_id]
    return np.array(pairs, dtype=np.int64).reshape(-1, 2).T


NO_LINKS = np.zeros((2, 0), dtype=np.int64)


def see(facts: wildfire_env.DecisionFacts, fact_list: FactList, neighbour_ids: dict[str, list[str]] | None) -> Decision:
    """Turn the simulator's facts into what the network sees. neighbour_ids = None leaves the links out (they take much memory)."""
    cells, fire = fact_list.to_numbers(facts)
    links = NO_LINKS if neighbour_ids is None else neighbour_links([cell.cell_id for cell in facts.cells], neighbour_ids)
    return Decision(cells, fire, links)


def make_batch(decisions: list[Decision], device: str = "cpu") -> Batch:
    """Join decisions with different numbers of cells into one Batch."""
    counts = [len(d.cells) for d in decisions]
    first_row = np.cumsum([0] + counts[:-1])   # where each decision's cells start in the long table
    return Batch(
        cells=torch.from_numpy(np.concatenate([d.cells for d in decisions])).to(device),
        fire=torch.from_numpy(np.stack([d.fire for d in decisions])).to(device),
        links=torch.from_numpy(np.concatenate([d.links + start for d, start in zip(decisions, first_row)], axis=1)).to(device),
        decision=torch.from_numpy(np.repeat(np.arange(len(decisions)), counts)).to(device))


def small_network(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    """Two layers of `hidden` neurons, then the outputs."""
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, outputs))


class CellNetwork(nn.Module):
    """The first, plain network. It ignores the links: a cell knows its neighbours only through its own facts."""

    uses_links = False

    def __init__(self, cell_facts: int, fire_facts: int, hidden: int = 64):
        super().__init__()
        self.describe_cell = nn.Sequential(nn.Linear(cell_facts, hidden), nn.Tanh())
        summary = 2 * hidden + fire_facts   # average and maximum over the cells, and the facts of the fire
        self.score_cell = small_network(hidden + summary, hidden, 1)   # the same network for every cell
        self.score_wait = small_network(summary, hidden, 1)
        self.estimate_value = small_network(summary, hidden, 1)
        for network in (self.score_cell, self.score_wait):
            # Small last layer: all scores start almost equal, so an untrained agent tries everything
            nn.init.orthogonal_(network[-1].weight, gain=0.01)
            nn.init.zeros_(network[-1].bias)

    def forward(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (scores, values).

        scores: (decisions, most cells in one decision + 1). Column i is cell i of that decision, the LAST column is waiting.
                Columns a decision has no cell for are -infinity, so they are never picked.
        values: (decisions), the estimated total reward from here to the end of the fire.
        """
        decisions = len(batch.fire)
        described = self.describe_cell(batch.cells)
        summary = torch.cat([*self._over_cells(described, batch.decision, decisions), batch.fire], dim=1)
        cell_scores = self.score_cell(torch.cat([described, summary[batch.decision]], dim=1)).squeeze(1)

        scores = one_row_per_decision(cell_scores, batch.decision, decisions)
        scores = torch.cat([scores, self.score_wait(summary)], dim=1)
        return scores, self.estimate_value(summary).squeeze(1)

    @staticmethod
    def _over_cells(described: torch.Tensor, decision: torch.Tensor, decisions: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The average and the maximum over the cells of each decision (0 if it has no cells)."""
        rows = decision.unsqueeze(1).expand_as(described)
        empty = described.new_zeros(decisions, described.shape[1])
        return (empty.scatter_reduce(0, rows, described, "mean", include_self=False),
                empty.scatter_reduce(0, rows, described, "amax", include_self=False))


def one_row_per_decision(cell_scores: torch.Tensor, decision: torch.Tensor, decisions: int) -> torch.Tensor:
    """Turn one long list of scores into a table with one row per decision, filled up with -infinity."""
    counts = torch.bincount(decision, minlength=decisions)
    first_row = torch.cumsum(counts, 0) - counts
    column = torch.arange(len(decision), device=decision.device) - first_row[decision]
    table = cell_scores.new_full((decisions, int(counts.max())), -torch.inf)
    return table.index_put((decision, column), cell_scores)


# The network classes that can be trained, by name. All are made with (number of cell facts, number of fire facts).
NETWORKS: dict[str, type[nn.Module]] = {"CellNetwork": CellNetwork}


def save_agent(path: str, network: nn.Module, fact_list: FactList) -> None:
    """Save a network with its class and its facts, so it can never be given the wrong ones."""
    torch.save({"network": type(network).__name__, "cell_facts": list(fact_list.cell), "fire_facts": list(fact_list.fire),
                "weights": {name: weight.cpu() for name, weight in network.state_dict().items()}}, path)


def load_agent(path: str) -> tuple[nn.Module, FactList]:
    """The network (on the CPU) and the facts it was trained with."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    fact_list = FactList(tuple(saved["cell_facts"]), tuple(saved["fire_facts"]))
    network = NETWORKS[saved["network"]](len(fact_list.cell), len(fact_list.fire))
    network.load_state_dict(saved["weights"])
    return network, fact_list
