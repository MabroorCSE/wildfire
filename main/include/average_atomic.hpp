#pragma once

#include <algorithm>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cadmium/core/modeling/atomic.hpp>
#include <cadmium/celldevs/core/msg.hpp>
#include "cell_command.hpp"
#include "front_forecast.hpp"
#include "state.hpp"

struct AverageState
{
    std::unordered_map<std::string, State> lastStateByCell;
    std::unordered_set<std::string> ignitedAsOfLastSample;
    std::unordered_set<std::string> orderedCells;   // cells already sent a drop order (frontTargets() skips them)

    double time;   // s, sim time of this model's last event
    double timeToNextSample;
    double percentCellsIgnited;
    double reward;
    bool dispatchNext;   // true: the next event sends the pending orders; false: it takes a sample

    //Starts with a dispatch at dispatchDelay, so orders chosen at t = 0 go out right away.
    explicit AverageState(double dispatchDelay)
        : lastStateByCell(), ignitedAsOfLastSample(), orderedCells(), time(0.0), timeToNextSample(dispatchDelay),
          percentCellsIgnited(0.0), reward(0.0), dispatchNext(true) {}
};

inline std::ostream& operator<<(std::ostream& os, const AverageState& s)
{
    return os << s.percentCellsIgnited << "," << s.reward;
}

inline std::unordered_set<std::string> ignitedCellSet(const std::unordered_map<std::string, State>& lastStateByCell)
{
    std::unordered_set<std::string> ignited;
    for (const auto& [cellId, state] : lastStateByCell)
    {
        if (state.ignited)
        {
            ignited.insert(cellId);
        }
    }
    return ignited;
}

inline double computePercentIgnited(const std::unordered_map<std::string, State>& lastStateByCell, size_t ignitedCount)
{
    return lastStateByCell.empty() ? 0.0 : 100.0 * static_cast<double>(ignitedCount) / static_cast<double>(lastStateByCell.size());
}

//Counts cells ignited now but not at the last sample; re-ignitions after a suppression count too.
inline size_t countNewlyIgnited(const std::unordered_set<std::string>& ignitedNow, const std::unordered_set<std::string>& ignitedBefore)
{
    size_t count = 0;
    for (const auto& cellId : ignitedNow)
    {
        if (!ignitedBefore.count(cellId))
        {
            count++;
        }
    }
    return count;
}

//RL-environment side of the hybrid model. Tracks the full state of every cell, and recomputes
//its summary (percent on fire, reward) once per samplePeriod. requestActions() lets an outside
//driver (see rl_environment.hpp) order drops on any cells.
//Each period has two events: a sample at k * samplePeriod, then a dispatch dispatchDelay later that
//sends the orders chosen after that sample. Without the dispatch, orders waited for the next sample,
//so every drop landed one full samplePeriod late.
class AverageAtomic : public cadmium::Atomic<AverageState>
{
public:
    cadmium::BigPort<cadmium::celldevs::CellStateMessage<std::string, State>> cellStateIn;
    cadmium::Port<double> percentIgnitedOut;
    cadmium::Port<double> rewardOut;
    cadmium::Port<CellCommand> cellCommandOut;
    double samplePeriod;
    //Gap between a sample and its dispatch. Not physical: it only has to be longer than the 1e-6 s
    //that WildfireEnvironment::step() adds to each simulate() call, so the dispatch falls in the next
    //step, after the driver has chosen its orders.
    static constexpr double dispatchDelay = 1e-3;
    int cellsPerDecision;  // how many cells topDangerousCells() picks; change freely

    explicit AverageAtomic(const std::string& id, double samplePeriod = 3600.0, int cellsPerDecision = 1)
        : cadmium::Atomic<AverageState>(id, AverageState(dispatchDelay)),
          samplePeriod(samplePeriod), cellsPerDecision(cellsPerDecision)
    {
        cellStateIn = addInBigPort<cadmium::celldevs::CellStateMessage<std::string, State>>("cellStateIn");
        percentIgnitedOut = addOutPort<double>("percentIgnitedOut");
        rewardOut = addOutPort<double>("rewardOut");
        cellCommandOut = addOutPort<CellCommand>("cellCommandOut");
    }

    void requestActions(const std::vector<std::string>& targetCellIds) const
    {
        pendingActions = targetCellIds;
    }

    [[nodiscard]] double lastPercentIgnited() const { return state.percentCellsIgnited; }
    [[nodiscard]] double lastReward() const { return state.reward; }

    [[nodiscard]] std::vector<std::string> ignitedCellIds() const
    {
        auto ignited = ignitedCellSet(state.lastStateByCell);
        return {ignited.begin(), ignited.end()};
    }

    //Ranks currently-burning cells by rateOfSpread (fastest first) using everything this model
    //already knows about them, and returns the top cellsPerDecision ids -- the cells most worth
    //targeting right now.
    [[nodiscard]] std::vector<std::string> topDangerousCells() const
    {
        std::vector<std::pair<std::string, double>> burning;
        for (const auto& [cellId, cellState] : state.lastStateByCell)
        {
            if (cellState.ignited)
            {
                burning.emplace_back(cellId, cellState.rateOfSpread);
            }
        }
        std::sort(burning.begin(), burning.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });
        if (burning.size() > static_cast<size_t>(cellsPerDecision))
        {
            burning.resize(cellsPerDecision);
        }
        std::vector<std::string> result;
        result.reserve(burning.size());
        for (const auto& [cellId, rate] : burning)
        {
            result.push_back(cellId);
        }
        return result;
    }

    //Forecast ignition time of every unburnt cell next to the fire, soonest first (front_forecast.hpp).
    [[nodiscard]] std::vector<FrontCell> frontForecast() const
    {
        return forecastFront(state.lastStateByCell, state.time);
    }

    //The cellsPerDecision soonest front cells an aircraft at (fromX, fromY) flying at `speed` reaches while
    //they are still unburnt, leaving the next dispatch. Call between steps, when the next event is a dispatch.
    [[nodiscard]] std::vector<std::string> frontTargets(double fromX, double fromY, double speed) const
    {
        const double departureTime = state.time + state.timeToNextSample;
        return soonestReachableFrontCells(frontForecast(), departureTime, fromX, fromY, speed, state.orderedCells, cellsPerDecision);
    }

    void internalTransition(AverageState& s) const override
    {
        s.time += s.timeToNextSample;
        if (s.dispatchNext)
        {
            //Assumes the aircraft is idle and takes the order (true with 1800 s steps); a busy one drops it.
            s.orderedCells.insert(pendingActions.begin(), pendingActions.end());
            pendingActions.clear();
            s.dispatchNext = false;
            s.timeToNextSample = samplePeriod - dispatchDelay;
            return;
        }
        auto ignitedNow = ignitedCellSet(s.lastStateByCell);
        s.reward = -static_cast<double>(countNewlyIgnited(ignitedNow, s.ignitedAsOfLastSample));
        s.percentCellsIgnited = computePercentIgnited(s.lastStateByCell, ignitedNow.size());
        s.ignitedAsOfLastSample = std::move(ignitedNow);
        s.dispatchNext = true;
        s.timeToNextSample = dispatchDelay;
    }

    void externalTransition(AverageState& s, double e) const override
    {
        s.time += e;
        s.timeToNextSample -= e;
        for (const auto& msg : cellStateIn->getBag())
        {
            s.lastStateByCell[msg->cellId] = *msg->state;
        }
    }

    void output(const AverageState& s) const override
    {
        if (s.dispatchNext)
        {
            for (const auto& targetCellId : pendingActions)
            {
                cellCommandOut->addMessage(CellCommand{targetCellId});
            }
            return;
        }
        auto ignitedNow = ignitedCellSet(s.lastStateByCell);
        percentIgnitedOut->addMessage(computePercentIgnited(s.lastStateByCell, ignitedNow.size()));
        rewardOut->addMessage(-static_cast<double>(countNewlyIgnited(ignitedNow, s.ignitedAsOfLastSample)));
    }

    [[nodiscard]] double timeAdvance(const AverageState& s) const override
    {
        return s.timeToNextSample;
    }

private:
    mutable std::vector<std::string> pendingActions;
};
