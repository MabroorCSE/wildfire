#pragma once

#include <algorithm>
#include <string>
#include "state.hpp"

//Remaining-distance bookkeeping for the fire coming from one burning neighbour (FireProgress in state.hpp).
//Used by the cell (cell.hpp localComputation) and by the RL side's copy of the cell (front_forecast.hpp),
//so the forecast and the real fire agree.

//Bank the distance travelled up to `now` at the rate used since the last update, then switch to `rate`
//(the rate from now on). The first time a neighbour is seen, its trip starts at the neighbour's ignition.
inline const FireProgress& updateProgress(State& target, const std::string& neighbourId,
    double neighbourIgnitionTime, double rate, double now)
{
    auto [it, isNew] = target.progress.try_emplace(neighbourId, FireProgress{0.0, rate, neighbourIgnitionTime});
    FireProgress& p = it->second;
    p.covered += p.rate * (now - p.lastUpdate);
    p.lastUpdate = now;
    p.rate = rate;
    return p;
}

//When the fire arrives if it keeps going at `rate` (> 0) from p.lastUpdate on: only the distance left uses it.
inline double arrivalTime(const FireProgress& p, double distance, double rate)
{
    return p.lastUpdate + std::max(distance - p.covered, 0.0) / rate;
}
