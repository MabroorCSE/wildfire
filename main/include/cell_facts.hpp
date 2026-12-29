#pragma once

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>
#include "burnout.hpp"
#include "front_forecast.hpp"
#include "map_layout.hpp"
#include "state.hpp"
#include "weather.hpp"
#include "wind.hpp"

//Facts about the fire and about single cells for the RL agent. Facts only: nothing here says which cell is a good target.

//What the neighbours of one cell are doing now. Burnt-out neighbours are in none of the three counts.
struct NeighbourCounts
{
    int burning = 0;   // on fire and still able to spread
    int canBurn = 0;   // unburnt, and fire could spread into it
    int soaked = 0;    // unburnt, but fire could not spread into it now: too wet (or fuel that never burns)
};

//Sorts the neighbours of `cellId` into the three groups of NeighbourCounts. Works for any number of neighbours.
//`canBurn` = a function of a cell id: could fire spread into it now? The caller passes it in, so it can remember the answers.
template <typename CanBurn>
inline NeighbourCounts countNeighbours(const std::string& cellId, const std::unordered_map<std::string, State>& lastStateByCell,
    const NeighbourIds& neighbourIds, double now, CanBurn canBurn)
{
    NeighbourCounts counts;
    for (const std::string& neighbourId : neighbourIds.at(cellId))
    {
        const State& neighbour = lastStateByCell.at(neighbourId);
        if (isBurning(neighbour, now))
        {
            counts.burning++;
        }
        else if (!neighbour.ignited)
        {
            if (canBurn(neighbourId))
            {
                counts.canBurn++;
            }
            else
            {
                counts.soaked++;
            }
        }
    }
    return counts;
}

//The highest 1-hour moisture (%) at which fire could still spread into this cell from at least one neighbour (0 = it never burns).
//Depends on the fuel, wind and slope only, so it stays the same during a fire: work it out once per cell and keep it.
inline double wettestThatBurns(const std::string& cellId, const std::unordered_map<std::string, State>& lastStateByCell, const NeighbourIds& neighbourIds)
{
    State cell = lastStateByCell.at(cellId);   // a copy, to try moistures on
    const auto& ids = neighbourIds.at(cellId);
    const auto burnsAt = [&](double moisture) {
        cell.moistureOneHour = moisture;
        return std::any_of(ids.begin(), ids.end(), [&](const std::string& id) { return spreadBetween(lastStateByCell.at(id), cell).rate > 0.0; });
    };
    double burns = 0.0;
    double tooWet = 250.0;   // the most that water can give (water.hpp)
    //Wetter fuel never burns better, so there is one limit: halve the interval around it.
    while (tooWet - burns > 0.001)
    {
        const double middle = (burns + tooWet) / 2.0;
        (burnsAt(middle) ? burns : tooWet) = middle;
    }
    return burns;
}

//Seconds until a cell that is too wet to burn now has dried to `limit` (wettestThatBurns), if no more water lands on it. Infinity
//if it has ignited, or takes longer than `maxWait`. `cell` must be dried up to now. This is driedMoisture (drying.hpp), solved for the time.
inline double timeUntilCanBurn(const State& cell, double limit, const Weather& weather, double maxWait)
{
    const double driest = equilibriumMoisture(weather);
    if (cell.ignited || limit <= driest)
    {
        return std::numeric_limits<double>::infinity();
    }
    const double wait = dryingTimeConstant(weather, windAt10m(cell)) * std::log((cell.moistureOneHour - driest) / (limit - driest));
    return wait <= maxWait ? std::max(wait, 1.0) : std::numeric_limits<double>::infinity();   // at least 1 s: 0 means "can burn now"
}

//How many drops can land on a cell before the fire gets there, if the aircraft leaves base at `departure` and does nothing else.
//At most `maxDrops`: more than a few makes no difference, and a cell the fire never reaches has time for any number.
//flightTime and roundTripTime (s) as in aircraft.hpp; departure and fireArrival are absolute sim times (s).
inline int dropsBeforeFire(double flightTime, double roundTripTime, double departure, double fireArrival, int maxDrops)
{
    const double spare = fireArrival - (departure + flightTime);   // from the first landing to the fire
    if (spare <= 0.0)
    {
        return 0;
    }
    return static_cast<int>(std::min(std::ceil(spare / roundTripTime), static_cast<double>(maxDrops)));
}

//For every forecast cell: how many cells the fire reaches THROUGH it, on its fastest way to each of them.
//`ahead` = the result of forecastAhead, soonest first. It covers only what that forecast covers, so run it on the whole map.
//Not the number of cells a drop would save: the fire can go around a wet cell, only later.
inline std::unordered_map<std::string, int> countCellsBehind(const std::vector<AheadCell>& ahead)
{
    std::unordered_map<std::string, int> behind;
    //Latest first, so a cell's own number is complete before it is added to the cell in front of it.
    for (auto cell = ahead.rbegin(); cell != ahead.rend(); ++cell)
    {
        const int throughThisCell = behind[cell->cellId] + 1;   // the cells behind it, and itself
        if (!cell->cameFrom.empty())
        {
            behind[cell->cameFrom] += throughThisCell;
        }
    }
    return behind;
}

//Where a cell lies as seen from some point, measured along the wind instead of by compass (metres).
struct WindOffset
{
    double downwind = 0.0;   // negative = upwind
    double sideways = 0.0;   // positive = to the right when looking downwind
};

//Turns a distance east and north into a WindOffset. windFrom = degrees from north that the wind comes FROM.
inline WindOffset alongWind(double east, double north, double windFrom)
{
    const double blowsTo = (windFrom + 180.0) * M_PI / 180.0;
    const double windEast = std::sin(blowsTo);
    const double windNorth = std::cos(blowsTo);
    return {east * windEast + north * windNorth, east * windNorth - north * windEast};
}

//The middle of everything that has ignited, and the average wind direction there.
struct FireCentre
{
    double x;
    double y;
    double windFrom;   // degrees from north, where the wind comes FROM
};

//Call it only when something has ignited.
inline FireCentre fireCentre(const std::unordered_map<std::string, State>& lastStateByCell)
{
    double x = 0.0, y = 0.0, east = 0.0, north = 0.0;
    int count = 0;
    for (const auto& [cellId, cell] : lastStateByCell)
    {
        if (cell.ignited)
        {
            x += cell.x;
            y += cell.y;
            //Directions are averaged as arrows: the plain average of 350 and 10 degrees would be 180 instead of 0
            east += std::sin(cell.windDirection * M_PI / 180.0);
            north += std::cos(cell.windDirection * M_PI / 180.0);
            count++;
        }
    }
    return {x / count, y / count, std::atan2(east, north) * 180.0 / M_PI};
}

//Everything the agent is told about one cell it could drop on. Times are in seconds from now.
//To add a fact: a field here, a line in gatherCellFacts (or facts() in rl_environment.hpp), a line in python/wildfire_env.cpp.
struct CellFacts
{
    std::string cellId;     // for the order, not a fact for the network
    int steps;              // from the fire: 1 = touches it
    double timeToFire;      // until the fire arrives; infinity if it is not forecast to within `until`
    int cellsBehind;        // cells the fire reaches through this one before the end of the run (countCellsBehind)
    double moisture;        // %, fine fuel, dried up to now
    double timeUntilCanBurn;   // 0 = fire could spread into it now; infinity = never
    NeighbourCounts neighbours;
    int stepsToEdge;        // 0 = on the map's edge
    WindOffset fromFire;      // from the fire's centre
    WindOffset fromLastDrop;  // from the last target; 0, 0 if there is none yet (FireFacts::hasDropped)
    bool isLastTarget;
    int dropsBeforeFire;    // depends on the aircraft, so filled in by rl_environment.hpp
};

//How long after the end of the run (s) a fire still counts: what it would burn by then without the helicopter is charged at the
//end (python/fire_env.py), so the forecast looks that far too. One more run length (20 h). Our choice, not a physical value.
inline constexpr double afterEnd = 72000.0;

//The facts about every unburnt cell up to maxSteps from the fire, in the order of their ids. `ahead` = forecastAhead for the
//whole map up to `until` (s, absolute), `beforeEnd` = the part of it before the end of the run. Cells the fire is not forecast to reach are included.
//`lastTarget` = cell id of the last order, empty if none.
//`moistureLimit` = a function of a cell id that gives its wettestThatBurns. dropsBeforeFire is left at 0.
template <typename MoistureLimit>
inline std::vector<CellFacts> gatherCellFacts(const std::unordered_map<std::string, State>& lastStateByCell, const NeighbourIds& neighbourIds,
    const std::unordered_map<std::string, int>& edgeSteps, const std::vector<AheadCell>& ahead, const std::vector<AheadCell>& beforeEnd, double now, const Weather& weather,
    int maxSteps, double until, const std::string& lastTarget, MoistureLimit moistureLimit)
{
    const auto behind = countCellsBehind(beforeEnd);
    std::unordered_map<std::string, double> arrival;
    for (const AheadCell& cell : ahead)
    {
        arrival[cell.cellId] = cell.arrivalTime;
    }

    //canStillBurn runs the fire model and neighbours share neighbours, so ask once per cell and remember the answer
    std::unordered_map<std::string, bool> known;
    const auto canBurn = [&](const std::string& cellId) {
        if (!known.contains(cellId))
        {
            known[cellId] = canStillBurn(cellId, lastStateByCell, neighbourIds, now, weather);
        }
        return known.at(cellId);
    };

    const FireCentre centre = fireCentre(lastStateByCell);
    std::vector<CellFacts> facts;
    for (const auto& [cellId, steps] : stepsFromFire(lastStateByCell, neighbourIds, now, maxSteps))
    {
        const bool reached = arrival.contains(cellId);
        State cell = lastStateByCell.at(cellId);   // a copy, to dry it up to now
        dryToNow(cell, now, weather);
        CellFacts f;
        f.cellId = cellId;
        f.steps = steps;
        f.timeToFire = reached ? arrival.at(cellId) - now : std::numeric_limits<double>::infinity();
        f.cellsBehind = behind.contains(cellId) ? behind.at(cellId) : 0;
        f.moisture = cell.moistureOneHour;
        f.timeUntilCanBurn = canBurn(cellId) ? 0.0 : timeUntilCanBurn(cell, moistureLimit(cellId), weather, until - now);
        f.neighbours = countNeighbours(cellId, lastStateByCell, neighbourIds, now, canBurn);
        f.stepsToEdge = edgeSteps.at(cellId);
        f.fromFire = alongWind(cell.x - centre.x, cell.y - centre.y, centre.windFrom);
        if (!lastTarget.empty())
        {
            const State& last = lastStateByCell.at(lastTarget);
            f.fromLastDrop = alongWind(cell.x - last.x, cell.y - last.y, centre.windFrom);
        }
        f.isLastTarget = cellId == lastTarget;
        f.dropsBeforeFire = 0;
        facts.push_back(f);
    }
    std::sort(facts.begin(), facts.end(), [](const CellFacts& a, const CellFacts& b) { return a.cellId < b.cellId; });
    return facts;
}

//Everything the agent is told about the fire as a whole. Times are in seconds from now.
//No wind direction: an angle on its own says nothing here, so each cell's position is given relative to the wind instead.
struct FireFacts
{
    int cellsBurned = 0;       // ignited so far, burnt-out ones included
    int cellsBurning = 0;      // still able to spread
    int ignitedLastHour = 0;   // recent growth
    int cellsForecast = 0;     // more cells that ignite before the end of the run if no more water is dropped
    double timeToEdge = std::numeric_limits<double>::infinity();   // until the fire reaches the map's edge; 0 = it has; infinity = not before the end
    double timeLeft = 0.0;     // until the end of the run
    double windSpeed = 0.0;    // km/h at 10 m, average over the map
    double temperature = 0.0;  // °C
    double humidity = 0.0;     // %
    bool stillSpreading = false;   // some cell is forecast to ignite, also up to afterEnd after the end of the run
    bool hasDropped = false;   // an order has been given before (else CellFacts::fromLastDrop means nothing)
};

//The facts about the whole fire. `beforeEnd` as in gatherCellFacts, `endOfRun` in s (absolute).
inline FireFacts gatherFireFacts(const std::unordered_map<std::string, State>& lastStateByCell,
    const std::unordered_map<std::string, int>& edgeSteps, const std::vector<AheadCell>& beforeEnd, double now, const Weather& weather, double endOfRun)
{
    FireFacts f;
    double windSum = 0.0;
    for (const auto& [cellId, cell] : lastStateByCell)
    {
        windSum += windAt10m(cell);
        if (!cell.ignited)
        {
            continue;
        }
        f.cellsBurned++;
        f.cellsBurning += isBurning(cell, now);   // true counts as 1
        f.ignitedLastHour += cell.ignitionTime > now - 3600.0;
        if (edgeSteps.at(cellId) == 0)
        {
            f.timeToEdge = 0.0;
        }
    }
    for (const AheadCell& cell : beforeEnd)
    {
        if (edgeSteps.at(cell.cellId) == 0)
        {
            f.timeToEdge = std::min(f.timeToEdge, cell.arrivalTime - now);
        }
    }
    f.cellsForecast = static_cast<int>(beforeEnd.size());
    f.timeLeft = endOfRun - now;
    f.windSpeed = windSum / static_cast<double>(lastStateByCell.size());
    f.temperature = weather.temperature;
    f.humidity = weather.relativeHumidity;
    return f;
}

//What the agent sees at one decision point.
struct DecisionFacts
{
    FireFacts fire;
    std::vector<CellFacts> cells;   // the cells it can choose from
};

//Both sets of facts, from one forecast of the whole map (that forecast is the slow part). It looks past the end of the run (afterEnd):
//otherwise a fire that only smoulders on at the end looks the same as one that is out.
template <typename MoistureLimit>
inline DecisionFacts gatherFacts(const std::unordered_map<std::string, State>& lastStateByCell, const NeighbourIds& neighbourIds,
    const std::unordered_map<std::string, int>& edgeSteps, double now, const Weather& weather, int maxSteps, double endOfRun,
    const std::string& lastTarget, MoistureLimit moistureLimit)
{
    const double until = endOfRun + afterEnd;
    const int noStepLimit = static_cast<int>(lastStateByCell.size());   // no cell is further away than this
    const auto ahead = forecastAhead(lastStateByCell, neighbourIds, now, weather, noStepLimit, until);
    std::vector<AheadCell> beforeEnd;
    std::copy_if(ahead.begin(), ahead.end(), std::back_inserter(beforeEnd), [endOfRun](const AheadCell& cell) { return cell.arrivalTime <= endOfRun; });
    FireFacts fire = gatherFireFacts(lastStateByCell, edgeSteps, beforeEnd, now, weather, endOfRun);
    fire.stillSpreading = !ahead.empty();
    fire.hasDropped = !lastTarget.empty();
    return {fire, gatherCellFacts(lastStateByCell, neighbourIds, edgeSteps, ahead, beforeEnd, now, weather, maxSteps, until, lastTarget, moistureLimit)};
}
