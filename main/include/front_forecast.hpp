#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "burnout.hpp"
#include "drying.hpp"
#include "fire_progress.hpp"
#include "spread.hpp"
#include "state.hpp"
#include "water.hpp"

//An unburnt cell next to the fire and when the fire is forecast to reach it.
struct FrontCell
{
    std::string cellId;
    double x;
    double y;
    double ignitionTime;   // s, absolute sim time
};

//Cell ids are "<x>_<y>" in whole metres (config/*.json).
inline std::string cellIdAt(int x, int y)
{
    return std::to_string(x) + "_" + std::to_string(y);
}

//The ignited cells around `target`, burnt-out ones included: a replay can start before they burnt out (Moore neighbourhood, cellSize apart), as (cell id, state).
inline std::vector<std::pair<std::string, const State*>> burningNeighbours(
    const std::unordered_map<std::string, State>& lastStateByCell, const State& target, int cellSize = 30)
{
    std::vector<std::pair<std::string, const State*>> burning;
    for (int dx = -1; dx <= 1; dx++)
    {
        for (int dy = -1; dy <= 1; dy++)
        {
            auto it = lastStateByCell.find(cellIdAt(target.x + dx * cellSize, target.y + dy * cellSize));
            if ((dx != 0 || dy != 0) && it != lastStateByCell.end() && it->second.ignited)
            {
                burning.emplace_back(it->first, &it->second);
            }
        }
    }
    return burning;
}

//Result of one wake-up of a copied cell (s, absolute sim time; infinity = never).
struct WakeUp
{
    double arrival;    // when the fire arrives if the rates stay as they are now
    double nextWakeUp; // when the rates change next: a drying re-check, or a neighbour igniting
};

//Does to a copied cell what the real one does when it wakes up at time t (cell.hpp): dry, then update the
//progress of the fire from each burning neighbour.
inline WakeUp wakeUpCopy(State& cell, const std::vector<std::pair<std::string, const State*>>& burning, double t,
    const Weather& weather)
{
    const double never = std::numeric_limits<double>::infinity();
    WakeUp result{never, never};
    dryToNow(cell, t, weather);
    const bool drying = isStillDrying(cell, weather);
    for (const auto& [neighbourId, neighbour] : burning)
    {
        //While the cell dries its rate depends on the time, so a neighbour counts only from its ignition on.
        //Once dry the rate is constant, and all neighbours can be handled in one go.
        if (drying && neighbour->ignitionTime > t)
        {
            result.nextWakeUp = std::min(result.nextWakeUp, neighbour->ignitionTime);
            continue;
        }
        if (!isBurning(*neighbour, t))
        {
            continue;   // burnt out by then
        }
        const Spread spread = spreadBetween(*neighbour, cell);
        const FireProgress& progress = updateProgress(cell, neighbourId, neighbour->ignitionTime, spread.rate, t);
        if (spread.rate > 0.0)
        {
            const double arrival = arrivalTime(progress, spread.distance, spread.rate);
            //Else it burns out before its fire gets here. One re-check interval of margin, because for wet cells the
            //forecast runs slightly late: a near miss stays on the list instead of being called safe.
            if (arrival <= neighbour->burnoutTime + dryingRecheckInterval)
            {
                result.arrival = std::min(result.arrival, arrival);
            }
        }
        if (drying)
        {
            result.nextWakeUp = std::min(result.nextWakeUp, t + dryingRecheckInterval);
        }
    }
    return result;
}

//Predicts when an unburnt cell ignites, by replaying its wake-ups from its last update on. `cell` is a copy.
inline double forecastIgnition(State cell, const std::vector<std::pair<std::string, const State*>>& burning, const Weather& weather)
{
    double t = cell.lastMoistureUpdate;
    WakeUp next = wakeUpCopy(cell, burning, t, weather);
    while (next.arrival > next.nextWakeUp)
    {
        t = next.nextWakeUp;
        next = wakeUpCopy(cell, burning, t, weather);
    }
    return next.arrival;
}

//Applies a drop to the RL side's copy of a cell, as the real cell does: catch up to now, then wet, then switch to
//the new spread rates. (An unburnt cell publishes late or not at all, so its copy can lag behind.)
inline void applyDropToCopy(State& cell, const std::vector<std::pair<std::string, const State*>>& burning, double litres,
    double now, const Weather& weather)
{
    double t = cell.lastMoistureUpdate;
    while (t < now)
    {
        t = std::min(wakeUpCopy(cell, burning, t, weather).nextWakeUp, now);
    }
    wakeUpCopy(cell, burning, now, weather);
    cell.moistureOneHour = wetFineFuel(cell, litres);
    wakeUpCopy(cell, burning, now, weather);
}

//Forecasts the ignition time of every unburnt cell next to a burning one, with the same rules the cells use
//(cell.hpp): remaining distance, drying of wet cells, and burnout of the burning ones. So a soaked cell is listed too, with the time at which it
//will have dried enough to burn. A cell can still ignite earlier than forecast, from a neighbour that ignites later.
//Sorted soonest first (ties by id, so runs are repeatable).
inline std::vector<FrontCell> forecastFront(const std::unordered_map<std::string, State>& lastStateByCell, double now,
    const Weather& weather)
{
    std::vector<FrontCell> front;
    for (const auto& [cellId, cell] : lastStateByCell)
    {
        if (cell.ignited)
        {
            continue;
        }
        const auto burning = burningNeighbours(lastStateByCell, cell);
        //skip cells that no fire threatens any more
        if (std::none_of(burning.begin(), burning.end(), [now](const auto& b) { return isBurning(*b.second, now); }))
        {
            continue;
        }
        const double ignitionTime = forecastIgnition(cell, burning, weather);
        if (ignitionTime < std::numeric_limits<double>::infinity())
        {
            front.push_back(FrontCell{cellId, double(cell.x), double(cell.y), std::max(now, ignitionTime)});
        }
    }
    std::sort(front.begin(), front.end(), [](const FrontCell& a, const FrontCell& b) {
        return a.ignitionTime != b.ignitionTime ? a.ignitionTime < b.ignitionTime : a.cellId < b.cellId;
    });
    return front;
}

//The `count` soonest front cells the aircraft reaches before the fire does: arrival = departureTime + flight time
//from (fromX, fromY) at `speed`, and the cell must still be unburnt then (arrival < forecast ignition).
inline std::vector<std::string> soonestReachableFrontCells(const std::vector<FrontCell>& front, double departureTime,
    double fromX, double fromY, double speed, int count)
{
    std::vector<std::string> targets;
    for (const FrontCell& cell : front)
    {
        if (static_cast<int>(targets.size()) >= count)
        {
            break;
        }
        const double arrival = departureTime + std::hypot(cell.x - fromX, cell.y - fromY) / speed;
        if (arrival < cell.ignitionTime)
        {
            targets.push_back(cell.cellId);
        }
    }
    return targets;
}
