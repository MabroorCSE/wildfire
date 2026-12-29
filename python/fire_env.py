"""One random fire as a game for the agent: reset() starts it, step() plays one decision.

Same shape as a Gymnasium environment (reset and step return the same things in the same order), without needing the package:
the number of cells to choose from changes at every decision, and Gymnasium's standard spaces have a fixed size.

    env = FireEnv()
    facts, info = env.reset(seed=1000, delay_hours=6)
    while facts is not None:
        action = ...   # 0 to len(facts.cells) - 1: drop on that cell; len(facts.cells): wait
        facts, reward, terminated, truncated, info = env.step(action)
"""
import tempfile

import compare_strategies
import random_fires
import wildfire_env

MAX_STEPS = 4   # how far from the fire the agent can drop, in cells


def cell_value(cell_id: str) -> float:
    """What it costs when this cell burns. Every cell counts the same for now; later: forest, road, town."""
    return 1.0


def reward_for(newly_burned: set[str]) -> float:
    """Minus the value of the cells that burned since the last decision. No bonus for any tactic."""
    return -sum(cell_value(cell_id) for cell_id in newly_burned)


class FireEnv:
    def __init__(self, map_path: str = compare_strategies.MAP_PATH, horizon: float = compare_strategies.HORIZON):
        self.map_path = map_path
        self.horizon = horizon
        self.cells = random_fires.load_cells(map_path)
        self.sim: wildfire_env.WildfireEnvironment | None = None   # the simulator of the current fire
        self.facts: wildfire_env.DecisionFacts | None = None       # what the agent sees now; None = the fire is over
        self.burned: set[str] = set()
        self.unfinished: set[str] = set()   # cells it would still burn after the end (compare_strategies.still_to_burn)
        self.drops = 0
        self._config_dir = tempfile.TemporaryDirectory()   # the simulator reads each fire from a file

    def reset(self, *, seed: int, delay_hours: float) -> tuple[wildfire_env.DecisionFacts, dict]:
        """Start the random fire of this seed (the same one as in compare_strategies.py) and run it until the helicopter's first
        decision, `delay_hours` after ignition."""
        self.close()
        compare_strategies.write_fires(self.map_path, range(seed, seed + 1), self._config_dir.name)
        self.sim = wildfire_env.WildfireEnvironment(   # starts the fire too, so no sim.reset() here
            compare_strategies.fire_config_path(self._config_dir.name, seed), self.horizon,
            cells_per_decision=len(self.cells) + 1,   # as strategies.py needs
            weather=compare_strategies.weather_of_fire(self.cells, seed), first_order_delay=delay_hours * 3600.0)
        self.burned = set(self.sim.ignited_cells())
        self.unfinished = set()
        self.drops = 0
        self.facts = self.sim.facts(MAX_STEPS)
        return self.facts, self._info()

    def step(self, action: int) -> tuple[wildfire_env.DecisionFacts | None, float, bool, bool, dict]:
        """Drop on facts.cells[action], or wait if action == len(facts.cells). Runs until the next decision.

        At the end of the run, the cells the fire is forecast to burn in the next 20 h without the helicopter cost as much as burned ones. Without that, keeping a
        fire barely alive until the time is up would score as well as stopping it.

        Returns (facts, reward, terminated, truncated, info). `terminated` = the run is over, and facts is then None.
        `truncated` is always False: the time limit is part of the game, and the agent sees the time left.
        """
        if self.facts is None:
            raise RuntimeError("no fire is running: call reset() first")
        cells = self.facts.cells
        if not 0 <= action <= len(cells):
            raise ValueError(f"action must be 0 to {len(cells)}, got {action}")
        targets = [] if action == len(cells) else [cells[action].cell_id]
        _percent, _reward, over = self.sim.step(targets)
        self.drops += len(targets)

        burned = set(self.sim.ignited_cells())
        reward = reward_for(burned - self.burned)
        self.burned = burned
        if over:
            self.unfinished = compare_strategies.still_to_burn(self.sim)
            reward += reward_for(self.unfinished)
        self.facts = None if over else self.sim.facts(MAX_STEPS)
        return self.facts, reward, over, False, self._info()

    def close(self) -> None:
        """Stop the current fire, if there is one."""
        if self.sim is not None:
            self.sim.close()
        self.sim = None
        self.facts = None

    def _info(self) -> dict:
        """For reports only. The agent must not see it. The outcome comes only at the end, because it takes a forecast to work out."""
        info = {"cells_burned": len(self.burned), "drops": self.drops}
        if self.facts is None:
            info["outcome"] = self.sim.outcome()   # "stopped", "lost" or "burning"
            info["cells_to_come"] = len(self.unfinished)
        return info
