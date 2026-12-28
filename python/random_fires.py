"""Random fires: one seed gives one fire, so every strategy can be compared on the same set of fires."""
import json
import math
import random
from typing import NamedTuple


def parse_cell_id(cell_id: str) -> tuple[int, int]:
    """"500000_5000600" -> (500000, 5000600), in metres."""
    x, y = cell_id.split("_")
    return int(x), int(y)


def load_cells(map_path: str) -> dict[str, dict]:
    """The cells of a map: cell id -> {"neighborhood": ..., "state": ...}."""
    with open(map_path) as f:
        cells = json.load(f)["cells"]
    return {cell_id: cell for cell_id, cell in cells.items() if cell_id != "default"}  # "default" = shared settings


def edge_cells(cells: dict[str, dict]) -> list[str]:
    """Cells on the outline of the map: they have fewer neighbours than a cell in the middle. Works for any map shape."""
    full = max(len(cell["neighborhood"]) for cell in cells.values())
    return [cell_id for cell_id, cell in cells.items() if len(cell["neighborhood"]) < full]


def can_burn(cell: dict) -> bool:
    """False for water, rock, built-up land, ... (standard fuel models 91-99)."""
    return not 91 <= cell["state"]["fuelModelNumber"] <= 99


def possible_start_cells(cells: dict[str, dict], margin: float = 300.0) -> list[str]:
    """Cells a random fire can start in: able to burn and at least `margin` metres from the map's edge.

    The margin gives a fire room to grow before the end of the map cuts it off.
    """
    edge = [parse_cell_id(cell_id) for cell_id in edge_cells(cells)]
    # sorted: the same seed must give the same fire, whatever order the cells come in
    return sorted(
        cell_id for cell_id, cell in cells.items()
        if can_burn(cell) and min(math.dist(parse_cell_id(cell_id), e) for e in edge) >= margin
    )


def pick_start_cells(rng: random.Random, cells: dict[str, dict], count: int, margin: float = 300.0) -> list[str]:
    """Pick `count` different cells to start burning at t = 0."""
    return rng.sample(possible_start_cells(cells, margin), count)


class LaterFire(NamedTuple):
    """A fire that starts after t = 0."""
    cell_id: str
    start_time: float     # s after t = 0
    report_delay: float   # s from its start until the helicopter hears about it


def pick_later_fires(seed: int, cells: dict[str, dict], first_start_cells: list[str], count: int,
                     start_hours: tuple[float, float] = (2.0, 10.0), report_hours: tuple[float, float] = (1.0, 2.0),
                     distance: float = 300.0) -> list[LaterFire]:
    """`count` later fires for the random fire of this seed, each starting at least `distance` metres from every other start.

    The ranges are our choice: any value in them is equally likely. They have their own random numbers, so the first fire and
    the weather of a seed stay the same with or without later fires, and asking for more keeps the ones you had.
    """
    rng = random.Random(f"later fires {seed}")
    possible = possible_start_cells(cells)
    taken = [parse_cell_id(cell_id) for cell_id in first_start_cells]
    fires = []
    for _ in range(count):
        free = [cell_id for cell_id in possible if all(math.dist(parse_cell_id(cell_id), t) >= distance for t in taken)]
        if not free:
            raise ValueError(f"seed {seed}: no room for {count} later fires {distance:g} m apart, only {len(fires)} fit")
        cell_id = rng.choice(free)
        taken.append(parse_cell_id(cell_id))
        fires.append(LaterFire(cell_id, 3600.0 * rng.uniform(*start_hours), 3600.0 * rng.uniform(*report_hours)))
    return fires


def saturation_vapour_pressure(temperature: float) -> float:
    """The most water vapour air can hold at `temperature` (°C), as a pressure in hPa (Bolton 1980)."""
    return 6.112 * math.exp(17.67 * temperature / (temperature + 243.5))


def humidity_at(temperature: float) -> float:
    """Relative humidity (%) on a day at `temperature` (°C), with as much water in the air as on the average spread day
    (22.5 °C, 52 %). Hotter air can hold more water, so the same amount of it means a lower humidity."""
    return 52.0 * saturation_vapour_pressure(22.5) / saturation_vapour_pressure(temperature)


def bell_curve(rng: random.Random, mean: float, sd: float, low: float, high: float) -> float:
    """A random value that is likely near `mean` and rarer further out, never outside low..high (then it is redrawn)."""
    while True:
        value = rng.gauss(mean, sd)
        if low <= value <= high:
            return value


def random_weather(rng: random.Random) -> dict[str, float]:
    """Weather of a random fire spread day, to pass on as wildfire_env.Weather(**random_weather(rng)).

    Means and spreads: Ontario spread days (Podur & Wotton 2011, Table 1). The temperature SD is worked out from its middle
    half, 20 to 26 °C. Cutoffs are our choice, about 2 SD from the mean; 15 °C keeps the humidity below about 83 %.
    Humidity follows from the temperature.
    """
    temperature = bell_curve(rng, mean=22.5, sd=4.4, low=15.0, high=31.0)
    return {
        "temperature": temperature,
        "relative_humidity": humidity_at(temperature),
        "wind_speed_10m": bell_curve(rng, mean=12.8, sd=4.9, low=3.0, high=22.6),
    }


def write_fire_config(base_path: str, start_cells: list[str], out_path: str, later_fires: list[LaterFire] | None = None) -> None:
    """Copy the map at `base_path` to `out_path`, with exactly `start_cells` burning at t = 0, and `later_fires` after that."""
    with open(base_path) as f:
        config = json.load(f)
    cells = config["cells"]
    for cell_id, cell in cells.items():
        if cell_id != "default":  # "default" holds shared settings, not a cell
            cell["state"]["ignited"] = False
    for cell_id in start_cells:
        cells[cell_id]["state"]["ignited"] = True
    for fire in later_fires or []:
        cells[fire.cell_id]["state"].update(startTime=fire.start_time, reportDelay=fire.report_delay)
    with open(out_path, "w") as f:
        json.dump(config, f)
