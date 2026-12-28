#pragma once

#include <algorithm>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "map_layout.hpp"
#include "state.hpp"

//Which fires the aircraft knows about. A later fire (State::startTime) is unseen until it is reported, reportDelay seconds
//after it starts, or until it touches a fire that is already known. Fires that burn from t = 0 are always known: their
//delay is the first order delay.

//A burning fire that nobody has reported yet.
struct UnseenFire
{
    double reportTime;                       // s, absolute sim time
    std::unordered_set<std::string> cells;   // every cell it has ignited so far
};

//When the next unseen fire will be reported; inf if there is none.
inline double nextReportTime(const std::vector<UnseenFire>& unseen)
{
    double next = std::numeric_limits<double>::infinity();
    for (const UnseenFire& fire : unseen)
    {
        next = std::min(next, fire.reportTime);
    }
    return next;
}

//Forgets the unseen fires whose report time has come: from now on they are known.
inline void revealReported(std::vector<UnseenFire>& unseen, double now)
{
    std::erase_if(unseen, [now](const UnseenFire& fire) { return fire.reportTime <= now; });
}

//What a new ignition means for what is known.
enum class Sighting { Known, Unseen, UnseenFireFound };

//Call for every cell that ignites, after its state has been stored. Works out which fire it belongs to from its ignited neighbours:
//a known fire, unseen ones, or none (then a new fire starts here). When fires touch they become one: known if either is.
//Returns UnseenFireFound if an unseen fire became known this way.
inline Sighting noticeIgnition(std::vector<UnseenFire>& unseen, const std::string& cellId,
    const std::unordered_map<std::string, State>& lastStateByCell, const NeighbourIds& neighbourIds, double now)
{
    bool touchesKnown = false;
    bool touchesAny = false;
    std::vector<bool> touches(unseen.size(), false);   // which unseen fires this cell is next to
    for (const std::string& neighbourId : neighbourIds.at(cellId))
    {
        const auto it = lastStateByCell.find(neighbourId);
        if (it == lastStateByCell.end() || !it->second.ignited)
        {
            continue;
        }
        touchesAny = true;
        bool isUnseen = false;
        for (size_t i = 0; i < unseen.size(); i++)
        {
            if (unseen[i].cells.contains(neighbourId))
            {
                touches[i] = true;
                isUnseen = true;
            }
        }
        touchesKnown = touchesKnown || !isUnseen;
    }

    UnseenFire joined{std::numeric_limits<double>::infinity(), {cellId}};   // this cell plus the unseen fires it touches
    std::vector<UnseenFire> others;
    for (size_t i = 0; i < unseen.size(); i++)
    {
        if (touches[i])
        {
            joined.reportTime = std::min(joined.reportTime, unseen[i].reportTime);
            joined.cells.merge(unseen[i].cells);
        }
        else
        {
            others.push_back(std::move(unseen[i]));
        }
    }
    const bool touchedUnseen = joined.cells.size() > 1;
    unseen = std::move(others);
    if (touchesKnown)
    {
        return touchedUnseen ? Sighting::UnseenFireFound : Sighting::Known;
    }
    if (!touchesAny)
    {
        const double delay = lastStateByCell.at(cellId).reportDelay;
        if (delay <= 0.0)
        {
            return Sighting::Known;
        }
        joined.reportTime = now + delay;
    }
    unseen.push_back(std::move(joined));
    return Sighting::Unseen;
}

//The map as the aircraft knows it: cells of unseen fires look unburnt.
inline std::unordered_map<std::string, State> knownStates(std::unordered_map<std::string, State> lastStateByCell,
    const std::vector<UnseenFire>& unseen)
{
    for (const UnseenFire& fire : unseen)
    {
        for (const std::string& cellId : fire.cells)
        {
            State& cell = lastStateByCell.at(cellId);
            cell.ignited = false;
            cell.burnedOut = false;
            cell.ignitionTime = std::numeric_limits<double>::infinity();
            cell.burnoutTime = std::numeric_limits<double>::infinity();
        }
    }
    return lastStateByCell;
}
