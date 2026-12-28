#pragma once

#include <algorithm>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

//Everything the model needs to know about the shape of a map, worked out from the map itself, so that no code assumes
//a particular one (square or hexagonal cells, 10 m or 30 m, any size or place).

//The neighbours of every cell: cell id -> neighbour ids, itself excluded. Square maps have 8 (train_*), hexagonal
//ones 6 (map_1, map_2).
using NeighbourIds = std::unordered_map<std::string, std::vector<std::string>>;

//Cell ids are "<x>_<y>" in metres (config/*.json), '_' is assumed present.
inline std::pair<double, double> parseCellId(const std::string& id)
{
    size_t i = id.find('_');
    double x = std::stod(id.substr(0, i));
    double y = std::stod(id.substr(i+1));
    return {x, y};
}

//Ground area of one cell (m²) = spacing within a row x spacing between rows. Holds for a square grid and for a
//hexagonal one (rows shifted by half a cell). All cells of a map have the same size.
inline double cellAreaOf(const NeighbourIds& neighbourIds)
{
    double inRow = std::numeric_limits<double>::infinity();
    double betweenRows = std::numeric_limits<double>::infinity();
    for (const auto& [cellId, ids] : neighbourIds)
    {
        const auto [x, y] = parseCellId(cellId);
        for (const std::string& id : ids)
        {
            const auto [nx, ny] = parseCellId(id);
            if (ny == y)
            {
                inRow = std::min(inRow, std::abs(nx - x));
            }
            else
            {
                betweenRows = std::min(betweenRows, std::abs(ny - y));
            }
        }
    }
    const double area = inRow * betweenRows;
    if (area == std::numeric_limits<double>::infinity())
    {
        throw std::runtime_error("Cannot work out the cell size: the map needs at least two rows and two columns");
    }
    return area;
}

//Cells on the outline of the map: they have fewer neighbours than a cell in the middle. Works for any map shape. Same rule
//as edge_cells() in python/random_fires.py.
inline std::unordered_set<std::string> edgeCells(const NeighbourIds& neighbourIds)
{
    size_t full = 0;   // neighbours of a cell in the middle
    for (const auto& [cellId, ids] : neighbourIds)
    {
        full = std::max(full, ids.size());
    }
    std::unordered_set<std::string> edge;
    for (const auto& [cellId, ids] : neighbourIds)
    {
        if (ids.size() < full)
        {
            edge.insert(cellId);
        }
    }
    return edge;
}

//How many steps every cell is from the map's edge (0 = on it, 1 = touches an edge cell, ...). `edge` = edgeCells(neighbourIds).
//The map never changes, so work this out once and keep it.
inline std::unordered_map<std::string, int> stepsToEdge(const NeighbourIds& neighbourIds, const std::unordered_set<std::string>& edge)
{
    std::unordered_map<std::string, int> steps;
    std::queue<std::string> toVisit;
    for (const std::string& cellId : edge)
    {
        steps[cellId] = 0;
        toVisit.push(cellId);
    }
    while (!toVisit.empty())
    {
        const std::string cellId = toVisit.front();
        toVisit.pop();
        for (const std::string& neighbourId : neighbourIds.at(cellId))
        {
            //try_emplace adds the cell only if it has no number yet; the first one it gets is the smallest
            if (steps.try_emplace(neighbourId, steps.at(cellId) + 1).second)
            {
                toVisit.push(neighbourId);
            }
        }
    }
    return steps;
}

//Default aircraft base (where it refills) when none is given: `distance` metres east of the middle of the map. For a real
//place, pass the position of its real base or lake.
inline std::pair<double, double> baseEastOfCentre(const NeighbourIds& neighbourIds, double distance)
{
    double minX = std::numeric_limits<double>::infinity();
    double maxX = -std::numeric_limits<double>::infinity();
    double minY = std::numeric_limits<double>::infinity();
    double maxY = -std::numeric_limits<double>::infinity();
    for (const auto& [cellId, ids] : neighbourIds)
    {
        const auto [x, y] = parseCellId(cellId);
        minX = std::min(minX, x);
        maxX = std::max(maxX, x);
        minY = std::min(minY, y);
        maxY = std::max(maxY, y);
    }
    return {(minX + maxX) / 2.0 + distance, (minY + maxY) / 2.0};
}
