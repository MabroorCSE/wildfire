"""Simple hand-written strategies: where should the helicopter drop next?

Every strategy is a function (env, last_target) -> the next target cell id, or None to hold. `last_target` is the cell of
the previous drop on this fire (None at first), so a strategy needs no memory of its own.

Create the environment with a cells_per_decision larger than the map's number of cells: then env.front_targets() lists every
front cell the helicopter can reach before the fire does, soonest to ignite first.

get_strategy() turns a name such as "finish_cell" or "ahead:3" into a strategy.
"""
import math
from collections.abc import Callable

import wildfire_env

NO_STEP_LIMIT = 1_000_000   # more steps than any map has

Strategy = Callable[[wildfire_env.WildfireEnvironment, str | None], str | None]


def cells_wet_by(target: str) -> list[str]:
    """The cells that one drop aimed at `target` wets. Today only the target itself (simplification).

    For a line drop, return every cell of the line here. The simulator's own drop has to change with it.
    """
    return [target]


def needs_another_drop(env: wildfire_env.WildfireEnvironment, target: str) -> bool:
    """True while a drop aimed at `target` would still wet a cell that can burn."""
    return any(env.can_still_burn(cell) for cell in cells_wet_by(target))


def arrives_before_fire(env: wildfire_env.WildfireEnvironment, target: str) -> bool:
    """True if the helicopter gets to `target` before the fire, or if the fire is not forecast to get there at all."""
    threatened = {cell for cell, _ignition_time in env.front_forecast()}
    return target not in threatened or target in env.front_targets()


def never(env: wildfire_env.WildfireEnvironment, last_target: str | None) -> str | None:
    """No drops at all."""
    return None


def always_front(env: wildfire_env.WildfireEnvironment, last_target: str | None) -> str | None:
    """Thin and wide: the cell that will ignite soonest, among those the helicopter reaches in time."""
    targets = env.front_targets()
    return targets[0] if targets else None


def finish_cell(env: wildfire_env.WildfireEnvironment, last_target: str | None) -> str | None:
    """Deep: stay on the last cell until it is too wet to burn, then go on to the one always_front would pick."""
    if last_target is not None and needs_another_drop(env, last_target) and arrives_before_fire(env, last_target):
        return last_target
    return always_front(env, last_target)


def most_behind(env: wildfire_env.WildfireEnvironment, last_target: str | None) -> str | None:
    """Protect the most land: of the cells touching the fire, the one with the most cells forecast to burn through it (ties:
    soonest). Stays there until the fire is forecast not to get in before the end of the run. Written after seeing what the trained agent does."""
    facts = env.facts(1)
    threatened = [cell for cell in facts.cells if cell.time_to_fire <= facts.fire.time_left]   # facts() lists only cells the helicopter reaches in time
    if any(cell.cell_id == last_target for cell in threatened):
        return last_target
    if not threatened:
        return None
    return min(threatened, key=lambda cell: (-cell.cells_behind, cell.time_to_fire)).cell_id


def useful_cells(env: wildfire_env.WildfireEnvironment, forecast: list[wildfire_env.AheadCell]) -> list[wildfire_env.AheadCell]:
    """The forecast cells worth a drop now: the helicopter gets there before the fire, and they are not soaked already."""
    return [cell for cell in forecast if cell.aircraft_first and needs_another_drop(env, cell.cell_id)]


def should_finish(env: wildfire_env.WildfireEnvironment, last_target: str | None, forecast: list[wildfire_env.AheadCell]) -> bool:
    """True if the last cell needs another drop and the helicopter gets back there before the fire (same rule as finish_cell).

    A cell that is not in the forecast is not going to ignite, so there is time.
    """
    if last_target is None or not needs_another_drop(env, last_target):
        return False
    return all(cell.aircraft_first for cell in forecast if cell.cell_id == last_target)


def ahead(steps: int) -> Strategy:
    """Work `steps` cells away from the fire (1 = the cells touching it): take the one the fire reaches soonest, and finish it.

    If nothing there is worth a drop, work one step closer in, and so on.
    """
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")

    def choose(env: wildfire_env.WildfireEnvironment, last_target: str | None) -> str | None:
        forecast = env.forecast_ahead(steps)   # soonest first
        if should_finish(env, last_target, forecast):
            return last_target
        useful = useful_cells(env, forecast)
        if not useful:
            return None
        furthest = max(cell.steps for cell in useful)
        return next(cell.cell_id for cell in useful if cell.steps == furthest)

    return choose


def ahead_time(hours: float) -> Strategy:
    """Work where the fire will be `hours` from now, and finish each cell. So far ahead of a fast fire, close to a slow one.

    Takes the cell whose forecast arrival is closest to that time. If the fire reaches nothing useful within twice that
    time, takes the soonest cell touching the fire.
    """
    if not (hours > 0 and math.isfinite(hours)):
        raise ValueError(f"hours must be a positive number, got {hours}")

    def choose(env: wildfire_env.WildfireEnvironment, last_target: str | None) -> str | None:
        aim = env.time() + hours * 3600.0
        latest = env.time() + 2 * hours * 3600.0   # as far past the aim as now is before it
        forecast = env.forecast_ahead(NO_STEP_LIMIT, latest)
        if should_finish(env, last_target, forecast):
            return last_target
        useful = useful_cells(env, forecast)
        if useful:
            return min(useful, key=lambda cell: abs(cell.arrival_time - aim)).cell_id
        return ahead(1)(env, last_target)

    return choose


def get_strategy(name: str) -> Strategy:
    """ "never", "always_front", "finish_cell", "most_behind", "ahead:<steps>" (e.g. "ahead:3"), "ahead_time:<hours>" (e.g. "ahead_time:2") or
    "agent:<path>" for a trained agent."""
    if name.startswith("agent:"):
        import agent_strategy   # only here: it needs PyTorch, and the other strategies must work without it
        return agent_strategy.agent(name.removeprefix("agent:"))
    plain = {"never": never, "always_front": always_front, "finish_cell": finish_cell, "most_behind": most_behind}
    with_number = {"ahead": (ahead, int), "ahead_time": (ahead_time, float)}
    kind, colon, number = name.partition(":")
    if kind in plain and not colon:
        return plain[kind]
    if kind in with_number and colon:
        make, to_number = with_number[kind]
        return make(to_number(number))
    raise ValueError(f"unknown strategy {name!r}: use {', '.join(plain)}, ahead:<steps>, ahead_time:<hours> or agent:<path>")
