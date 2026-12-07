#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "spread.hpp"
#include "state.hpp"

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

//Forecasts the ignition time of every unburnt cell next to a burning one, with the same rule the cells use
//(cell.hpp localComputation): min over burning neighbours of neighbour.ignitionTime + distance / rate, clamped to now.
//Neighbours = the 8 cells around (Moore neighbourhood, cellSize apart), as in the configs.
//Uses the states the cells last published: an unburnt cell publishes only at t = 0 and at ignition, so a drop
//on it (moisture) is not seen here, and a cell can still ignite earlier from a neighbour that ignites later.
//Sorted soonest first (ties by id, so runs are repeatable).
inline std::vector<FrontCell> forecastFront(const std::unordered_map<std::string, State>& lastStateByCell, double now, int cellSize = 30)
{
    std::unordered_map<std::string, FrontCell> soonestByCell;
    for (const auto& [burningId, burning] : lastStateByCell)
    {
        if (!burning.ignited)
        {
            continue;
        }
        for (int dx = -1; dx <= 1; dx++)
        {
            for (int dy = -1; dy <= 1; dy++)
            {
                auto it = lastStateByCell.find(cellIdAt(burning.x + dx * cellSize, burning.y + dy * cellSize));
                if (it == lastStateByCell.end() || it->second.ignited)
                {
                    continue;   // off the map, itself, or already burning
                }
                const Spread spread = spreadBetween(burning, it->second);
                if (spread.rate == 0.0)
                {
                    continue;
                }
                const double ignitionTime = std::max(now, burning.ignitionTime + spread.distance / spread.rate);
                auto [entry, isNew] = soonestByCell.try_emplace(it->first, FrontCell{it->first, double(it->second.x), double(it->second.y), ignitionTime});
                if (!isNew && ignitionTime < entry->second.ignitionTime)
                {
                    entry->second.ignitionTime = ignitionTime;
                }
            }
        }
    }
    std::vector<FrontCell> front;
    front.reserve(soonestByCell.size());
    for (auto& [cellId, cell] : soonestByCell)
    {
        front.push_back(std::move(cell));
    }
    std::sort(front.begin(), front.end(), [](const FrontCell& a, const FrontCell& b) {
        return a.ignitionTime != b.ignitionTime ? a.ignitionTime < b.ignitionTime : a.cellId < b.cellId;
    });
    return front;
}

//The `count` soonest front cells the aircraft reaches before the fire does: arrival = departureTime + flight time
//from (fromX, fromY) at `speed`, and the cell must still be unburnt then (arrival < forecast ignition).
//Cells in `skip` (already ordered: their forecast ignores the water) are left out.
inline std::vector<std::string> soonestReachableFrontCells(const std::vector<FrontCell>& front, double departureTime,
    double fromX, double fromY, double speed, const std::unordered_set<std::string>& skip, int count)
{
    std::vector<std::string> targets;
    for (const FrontCell& cell : front)
    {
        if (static_cast<int>(targets.size()) >= count)
        {
            break;
        }
        const double arrival = departureTime + std::hypot(cell.x - fromX, cell.y - fromY) / speed;
        if (arrival < cell.ignitionTime && !skip.count(cell.cellId))
        {
            targets.push_back(cell.cellId);
        }
    }
    return targets;
}
