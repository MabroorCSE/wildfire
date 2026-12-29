"""The list of facts the network gets, and how each becomes a number of roughly -1 to 1 (networks learn badly from mixed units).

To give the network something new, add one line to CELL_FACTS or FIRE_FACTS, then train again. To train without some facts, make
a FactList without them. A trained network only works with the FactList it was trained with, so save the two together.
"""
import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

import wildfire_env

HOUR = 3600.0


def soon(seconds: float, half: float) -> float:
    """1 = now, 0.5 = in `half` seconds, 0 = never. Turns "infinity" into an ordinary number, and tells near times apart best."""
    return half / (half + seconds)


def size(count: int) -> float:
    """0 for none, about 1 for 1000 cells. Logarithmic: 10 or 20 cells is a big difference, 1010 or 1020 is not."""
    return math.log1p(count) / math.log(1000)


# One line per fact: its name, and how to get its number from a CellFacts (main/include/cell_facts.hpp).
CELL_FACTS: dict[str, Callable[[wildfire_env.CellFacts], float]] = {
    "steps from fire": lambda c: c.steps / 4,
    "fire arrives": lambda c: soon(c.time_to_fire, 2 * HOUR),
    "cells behind": lambda c: size(c.cells_behind),
    "moisture": lambda c: c.moisture / 50,
    "can burn again": lambda c: soon(c.time_until_can_burn, 4 * HOUR),   # 1 = it can burn now
    "burning neighbours": lambda c: c.burning_neighbours / 8,
    "burnable neighbours": lambda c: c.burnable_neighbours / 8,
    "soaked neighbours": lambda c: c.soaked_neighbours / 8,
    "steps to edge": lambda c: c.steps_to_edge / 20,
    "drops before fire": lambda c: c.drops_before_fire / 5,
    "downwind of fire": lambda c: c.downwind_from_fire / 500,
    "sideways of fire": lambda c: c.sideways_from_fire / 500,
    "downwind of last drop": lambda c: c.downwind_from_last_drop / 500,
    "sideways of last drop": lambda c: c.sideways_from_last_drop / 500,
    "is last target": lambda c: float(c.is_last_target),
}

# The same for the whole fire, from a FireFacts.
FIRE_FACTS: dict[str, Callable[[wildfire_env.FireFacts], float]] = {
    "cells burned": lambda f: size(f.cells_burned),
    "cells burning": lambda f: size(f.cells_burning),
    "ignited last hour": lambda f: size(f.ignited_last_hour),
    "cells forecast": lambda f: size(f.cells_forecast),
    "fire at edge": lambda f: soon(f.time_to_edge, 4 * HOUR),   # 1 = it is there
    "time left": lambda f: f.time_left / (20 * HOUR),
    "wind speed": lambda f: f.wind_speed / 20,
    "temperature": lambda f: (f.temperature - 22.5) / 10,
    "humidity": lambda f: (f.humidity - 50) / 25,
    "still spreading": lambda f: float(f.still_spreading),   # 0 = the fire is stopped
    "has dropped": lambda f: float(f.has_dropped),
}

# The facts that need the slower forecast of the whole map, to test whether they are worth it.
WHOLE_MAP_FACTS = {"cells behind", "cells forecast", "fire at edge"}


class FactList(NamedTuple):
    """The names of the facts a network uses, in order. The network's input sizes are the lengths of the two lists."""
    cell: tuple[str, ...] = tuple(CELL_FACTS)
    fire: tuple[str, ...] = tuple(FIRE_FACTS)

    def without(self, names: set[str]) -> "FactList":
        """The same list with some facts left out."""
        unknown = names - set(self.cell) - set(self.fire)
        if unknown:
            raise ValueError(f"not in this list: {sorted(unknown)}")
        return FactList(tuple(n for n in self.cell if n not in names), tuple(n for n in self.fire if n not in names))

    def to_numbers(self, facts: wildfire_env.DecisionFacts) -> tuple[np.ndarray, np.ndarray]:
        """(one row per cell, in the order of facts.cells, with one column per fact; one number per fact of the whole fire)."""
        cell_rows = [[CELL_FACTS[name](cell) for name in self.cell] for cell in facts.cells]
        cells = np.array(cell_rows, dtype=np.float32).reshape(len(facts.cells), len(self.cell))   # keeps its shape with 0 cells
        fire = np.array([FIRE_FACTS[name](facts.fire) for name in self.fire], dtype=np.float32)
        return cells, fire
