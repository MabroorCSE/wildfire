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
#include "map_layout.hpp"
#include "state.hpp"

struct AverageState
{
    std::unordered_map<std::string, State> lastStateByCell;
    std::unordered_set<std::string> ignitedAtLastDecision;

    double time;              // s, sim time of this model's last event
    double firstDecisionTime; // s, when the aircraft first becomes available; inf once that has passed
    double nextDispatchTime;  // s, when the pending orders go out; inf if no decision is waiting
    double percentCellsIgnited;
    double reward;            // -(cells newly ignited between the last two decision points)
    bool decisionNeeded;      // true from a decision point (t = 0 or aircraft ready) until its dispatch
    bool done;                // the horizon has been reached
    long dispatchCount;

    bool holding;             // the last decision sent no order, so the aircraft is idle at base
    int ignitionsSinceHold;   // cells ignited on the whole map since that decision
    int ignitionsToWaitFor;   // ask again after this many (set at the hold, see ignitionsBeforeAskingAgain)

    //The first decision point is at firstOrderDelay. If that is 0 it is already open at the start, with its dispatch at
    //dispatchDelay, so orders chosen at t = 0 go out right away.
    AverageState(double dispatchDelay, double firstOrderDelay)
        : lastStateByCell(), ignitedAtLastDecision(), time(0.0),
          firstDecisionTime(firstOrderDelay > 0.0 ? firstOrderDelay : std::numeric_limits<double>::infinity()),
          nextDispatchTime(firstOrderDelay > 0.0 ? std::numeric_limits<double>::infinity() : dispatchDelay),
          percentCellsIgnited(0.0), reward(0.0), decisionNeeded(firstOrderDelay <= 0.0), done(false), dispatchCount(0),
          holding(false), ignitionsSinceHold(0), ignitionsToWaitFor(1) {}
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

//Whether the fire has ever been on the map's edge. `ignited` stays true after a cell burns out, so this never goes back to false.
inline bool reachedEdge(const std::unordered_map<std::string, State>& lastStateByCell, const std::unordered_set<std::string>& edge)
{
    return std::any_of(edge.begin(), edge.end(), [&lastStateByCell](const std::string& cellId) {
        auto it = lastStateByCell.find(cellId);
        return it != lastStateByCell.end() && it->second.ignited;
    });
}

//Reason to ask again: the fire has grown as much as was forecast for one aircraft round trip.
inline bool fireGrewEnough(const AverageState& s)
{
    return s.ignitionsSinceHold >= s.ignitionsToWaitFor;
}

//While the aircraft holds: should the agent be asked again now? Every reason goes here, joined with ||.
//Later: a high-priority cell is burning or about to.
inline bool shouldAskAgain(const AverageState& s)
{
    return s.holding && fireGrewEnough(s);
}

//RL-environment side of the hybrid model. Tracks the state every cell last published, and is where decisions happen.
//Event-driven: a decision point is the first order delay (default t = 0), every time the aircraft reports ready (readyIn, end of refill), and,
//while the aircraft holds, when shouldAskAgain() says so (checked when cells publish). At a
//decision point it computes the reward since the last one and sets decisionNeeded; the driver (rl_environment.hpp)
//stops there, chooses orders with requestActions(), and a dispatch dispatchDelay later sends them to the aircraft.
//A last event at `horizon` ends the episode (done) and computes the final reward.
class AverageAtomic : public cadmium::Atomic<AverageState>
{
public:
    cadmium::BigPort<cadmium::celldevs::CellStateMessage<std::string, State>> cellStateIn;
    cadmium::Port<std::string> readyIn;
    cadmium::Port<CellCommand> dropIn;   // the aircraft's actual drops, to wet this model's copy of the cell
    cadmium::Port<CellCommand> cellCommandOut;
    double horizon;
    Weather weather;   // same as the cells'; both are set by WildfireHybridCoupled
    //Gap between a decision point and its dispatch. Not physical: it lets the driver stop the simulation after
    //the decision point and before the dispatch, to choose the orders.
    static constexpr double dispatchDelay = 1e-3;
    NeighbourIds neighbourIds;   // each cell's neighbours on this map, for the front forecast
    std::unordered_set<std::string> edge;   // cells on the map's edge: a fire that gets there counts as lost
    double cellArea;             // m², same as the cells'
    int cellsPerDecision;  // how many cells topDangerousCells() / frontTargets() pick

    explicit AverageAtomic(const std::string& id, NeighbourIds neighbourIds, double horizon = 72000.0, int cellsPerDecision = 1,
        double firstOrderDelay = 0.0)
        : cadmium::Atomic<AverageState>(id, AverageState(dispatchDelay, firstOrderDelay)),
          horizon(horizon), neighbourIds(std::move(neighbourIds)), edge(edgeCells(this->neighbourIds)), cellArea(cellAreaOf(this->neighbourIds)), cellsPerDecision(cellsPerDecision)
    {
        cellStateIn = addInBigPort<cadmium::celldevs::CellStateMessage<std::string, State>>("cellStateIn");
        readyIn = addInPort<std::string>("readyIn");
        dropIn = addInPort<CellCommand>("dropIn");
        cellCommandOut = addOutPort<CellCommand>("cellCommandOut");
    }

    //No targets = hold: the agent is asked again after ignitionsToWaitFor new ignitions (default: never).
    void requestActions(const std::vector<std::string>& targetCellIds,
        int ignitionsToWaitFor = std::numeric_limits<int>::max()) const
    {
        pendingActions = targetCellIds;
        pendingIgnitionsToWaitFor = ignitionsToWaitFor;
    }

    [[nodiscard]] double lastPercentIgnited() const { return state.percentCellsIgnited; }
    [[nodiscard]] double lastReward() const { return state.reward; }
    [[nodiscard]] bool decisionNeeded() const { return state.decisionNeeded; }
    [[nodiscard]] bool done() const { return state.done; }
    [[nodiscard]] long dispatchCount() const { return state.dispatchCount; }
    [[nodiscard]] double time() const { return state.time; }

    [[nodiscard]] std::vector<std::string> ignitedCellIds() const
    {
        auto ignited = ignitedCellSet(state.lastStateByCell);
        return {ignited.begin(), ignited.end()};
    }

    //Ranks currently-burning cells by rateOfSpread (fastest first) and returns the top cellsPerDecision ids.
    //Old targeting (TARGETING = "burning"): water on a burning cell does nothing, kept for comparison.
    [[nodiscard]] std::vector<std::string> topDangerousCells() const
    {
        std::vector<std::pair<std::string, double>> burning;
        for (const auto& [cellId, cellState] : state.lastStateByCell)
        {
            if (cellState.ignited && !cellState.burnedOut)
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
        return forecastFront(state.lastStateByCell, neighbourIds, state.time, weather);
    }

    //Whether fire could still spread into this cell now (front_forecast.hpp).
    [[nodiscard]] bool canStillBurn(const std::string& cellId) const
    {
        return ::canStillBurn(cellId, state.lastStateByCell, neighbourIds, state.time, weather);
    }

    //How the fire stands now. "lost": it reached the map's edge, and the map cannot show what happens beyond it (permanent;
    //the run still goes on to the horizon). "stopped": no cell is forecast to ignite any more. "burning": neither yet.
    [[nodiscard]] std::string outcome() const
    {
        if (reachedEdge(state.lastStateByCell, edge))
        {
            return "lost";
        }
        return frontForecast().empty() ? "stopped" : "burning";
    }

    //Forecast arrival of the fire at every cell up to maxSteps away from it, soonest first (front_forecast.hpp), and whether an
    //aircraft at (fromX, fromY) flying at `speed` gets there first, leaving at the next dispatch. Call at a decision point.
    [[nodiscard]] std::vector<AheadCell> forecastAhead(int maxSteps, double until, double fromX, double fromY, double speed) const
    {
        auto ahead = ::forecastAhead(state.lastStateByCell, neighbourIds, state.time, weather, maxSteps, until);
        for (AheadCell& cell : ahead)
        {
            const State& at = state.lastStateByCell.at(cell.cellId);
            cell.aircraftFirst = aircraftGetsThereFirst(at.x, at.y, cell.arrivalTime, state.nextDispatchTime, fromX, fromY, speed);
        }
        return ahead;
    }

    //The cellsPerDecision soonest front cells an aircraft at (fromX, fromY) flying at `speed` reaches while
    //they are still unburnt, leaving at the next dispatch. Call at a decision point, with that point's
    //frontForecast(): the forecast is slow, so the caller runs it once and passes it in.
    [[nodiscard]] std::vector<std::string> frontTargets(const std::vector<FrontCell>& front, double fromX, double fromY, double speed) const
    {
        return soonestReachableFrontCells(front, state.nextDispatchTime, fromX, fromY, speed, cellsPerDecision);
    }

    void internalTransition(AverageState& s) const override
    {
        const double due = nextEventTime(s);
        s.time = std::max(s.time, due);   // the exact time, not a sum that could round to just before it
        if (due == s.nextDispatchTime)
        {
            s.holding = pendingActions.empty();
            s.ignitionsToWaitFor = pendingIgnitionsToWaitFor;
            pendingActions.clear();
            s.decisionNeeded = false;
            s.nextDispatchTime = std::numeric_limits<double>::infinity();
            s.dispatchCount++;
            return;
        }
        if (due == s.firstDecisionTime)
        {
            //The aircraft is available: first decision. No reward yet, so the cells burned so far count in the first one.
            s.firstDecisionTime = std::numeric_limits<double>::infinity();
            s.decisionNeeded = true;
            s.nextDispatchTime = s.time + dispatchDelay;
            s.ignitionsSinceHold = 0;
            return;
        }
        //the horizon: last reward, then nothing more
        takeSample(s);
        s.done = true;
    }

    void externalTransition(AverageState& s, double e) const override
    {
        s.time += e;
        for (const auto& msg : cellStateIn->getBag())
        {
            auto it = s.lastStateByCell.find(msg->cellId);
            if (it != s.lastStateByCell.end() && !it->second.ignited && msg->state->ignited)
            {
                s.ignitionsSinceHold++;
            }
            s.lastStateByCell[msg->cellId] = *msg->state;
        }
        //An unburnt cell only publishes at ignition, so apply the drop here too (same rule as the cell),
        //otherwise the front forecast would not see the water.
        for (const CellCommand& drop : dropIn->getBag())
        {
            auto it = s.lastStateByCell.find(drop.targetCellId);
            if (it != s.lastStateByCell.end())
            {
                applyDropToCopy(it->second, burningNeighbours(s.lastStateByCell, neighbourIds, it->first), drop.litresDropped, cellArea, s.time, weather);
            }
        }
        if (!s.done && (!readyIn->empty() || shouldAskAgain(s)))
        {
            startDecision(s);
        }
    }

    void output(const AverageState& s) const override
    {
        if (nextEventTime(s) == s.nextDispatchTime)
        {
            for (const auto& targetCellId : pendingActions)
            {
                cellCommandOut->addMessage(CellCommand{targetCellId});
            }
        }
    }

    //Time left until this model's next own event; none once the horizon has passed.
    [[nodiscard]] double timeAdvance(const AverageState& s) const override
    {
        if (s.done)
        {
            return std::numeric_limits<double>::infinity();
        }
        return std::max(0.0, nextEventTime(s) - s.time);
    }

private:
    mutable std::vector<std::string> pendingActions;
    mutable int pendingIgnitionsToWaitFor = std::numeric_limits<int>::max();

    //When this model's next own event is due: the first decision, a pending dispatch or the horizon.
    [[nodiscard]] double nextEventTime(const AverageState& s) const
    {
        return std::min({s.firstDecisionTime, s.nextDispatchTime, horizon});
    }

    //Opens a decision point now: reward since the last one, then the driver stops and asks the agent.
    static void startDecision(AverageState& s)
    {
        takeSample(s);
        s.decisionNeeded = true;
        s.nextDispatchTime = s.time + dispatchDelay;
        s.holding = false;
        s.ignitionsSinceHold = 0;
    }

    //Reward = -(cells ignited since the last decision point), then that point moves to now.
    //The t = 0 decision takes no sample, so the cells that start ignited count in the first reward (as before).
    static void takeSample(AverageState& s)
    {
        auto ignitedNow = ignitedCellSet(s.lastStateByCell);
        s.reward = -static_cast<double>(countNewlyIgnited(ignitedNow, s.ignitedAtLastDecision));
        s.percentCellsIgnited = computePercentIgnited(s.lastStateByCell, ignitedNow.size());
        s.ignitedAtLastDecision = std::move(ignitedNow);
    }
};
