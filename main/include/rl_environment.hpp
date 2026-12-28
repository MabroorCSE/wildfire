#pragma once

#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>
#include <cadmium/core/simulation/root_coordinator.hpp>
#include "hybrid_coupled.hpp"

//Step-by-step driver for the hybrid model, used by the pybind11 bindings (python/wildfire_env.cpp).
//Event-driven: one step runs the simulation one event at a time until the next decision point (the aircraft
//reports ready, or the fire has grown enough during a hold) or the horizon. So a step has no fixed length.
class WildfireEnvironment
{
public:
    explicit WildfireEnvironment(std::string configFilePath, double horizon = 72000.0, int cellsPerDecision = 1,
        std::optional<std::pair<double, double>> base = std::nullopt, const Weather& weather = Weather(),
        double firstOrderDelay = 0.0)
        : configFilePath(std::move(configFilePath)), horizon(horizon), cellsPerDecision(cellsPerDecision), base(base), weather(weather), firstOrderDelay(firstOrderDelay)
    {
        reset();
    }

    double reset()
    {
        model = std::make_shared<WildfireHybridCoupled>("wildfireEnv", configFilePath, horizon, cellsPerDecision, base, weather, firstOrderDelay);
        coordinator = std::make_unique<cadmium::RootCoordinator>(model);
        coordinator->start();
        //Run the t = 0 events (every cell publishes its start state) but stop before the first dispatch,
        //so the first decision sees the fire.
        coordinator->simulate(AverageAtomic::dispatchDelay / 2);
        //With a first order delay, let the fire burn until the aircraft is available.
        while (!model->averageModel->decisionNeeded() && !model->averageModel->done())
        {
            coordinator->simulate(1L);   // one event time
        }
        return model->averageModel->lastPercentIgnited();
    }

    //targetCellIds: cells to drop on (0 to N), empty means hold. Runs until the next decision point (the dispatch has
    //gone out, then the aircraft is ready again or a hold ends, see shouldAskAgain) or the horizon.
    //Returns (% burned, reward since the last decision point, done).
    std::tuple<double, double, bool> step(std::vector<std::string> targetCellIds)
    {
        const auto& average = *model->averageModel;
        if (targetCellIds.empty())
        {
            average.requestActions({}, ignitionsToWaitFor());
        }
        else
        {
            average.requestActions(targetCellIds);
        }
        const long dispatchesBefore = average.dispatchCount();
        while (!average.done() && !(average.dispatchCount() > dispatchesBefore && average.decisionNeeded()))
        {
            coordinator->simulate(1L);   // one event time
        }
        return {average.lastPercentIgnited(), average.lastReward(), average.done()};
    }

    //Sim time (s) of the last decision point.
    double time() const
    {
        return model->averageModel->time();
    }

    std::vector<std::string> ignitedCells() const
    {
        return model->averageModel->ignitedCellIds();
    }

    //False if the cell has ignited or is too wet to burn right now (see canStillBurn in front_forecast.hpp).
    bool canStillBurn(const std::string& cellId) const
    {
        return model->averageModel->canStillBurn(cellId);
    }

    //"lost", "stopped" or "burning" (see AverageAtomic::outcome).
    std::string outcome() const
    {
        return model->averageModel->outcome();
    }

    std::vector<std::string> topDangerousCells() const
    {
        return model->averageModel->topDangerousCells();
    }

    //Unburnt cells next to the fire, soonest first, as (cell id, forecast ignition time in s).
    std::vector<std::pair<std::string, double>> frontForecast() const
    {
        std::vector<std::pair<std::string, double>> result;
        for (const FrontCell& cell : model->averageModel->frontForecast())
        {
            result.emplace_back(cell.cellId, cell.ignitionTime);
        }
        return result;
    }

    //Soonest front cells the aircraft reaches before the fire (see AverageAtomic::frontTargets).
    std::vector<std::string> frontTargets() const
    {
        return frontTargets(model->averageModel->frontForecast());
    }

    //The fire's forecast arrival at the cells up to maxSteps away from it, until `until` (s, absolute sim time), soonest first.
    //aircraftFirst counts the aircraft's flight from where it is now (see AverageAtomic::forecastAhead).
    std::vector<AheadCell> forecastAhead(int maxSteps, double until) const
    {
        const auto [x, y] = model->aircraft->position();
        return model->averageModel->forecastAhead(maxSteps, until, x, y, model->aircraft->speed);
    }

    //What the agent sees: the facts about the fire, and about each cell it can choose (every unburnt cell up to maxSteps from
    //the fire that the aircraft reaches before the fire does). Call at a decision point.
    DecisionFacts facts(int maxSteps) const
    {
        const int maxDrops = 5;   // count no further: two or three drops already soak a cell for hours
        const double now = model->averageModel->time();
        const double departure = model->averageModel->nextDispatchTime();
        DecisionFacts facts = model->averageModel->facts(maxSteps, model->aircraft->lastTarget());
        for (CellFacts& cell : facts.cells)
        {
            const auto [x, y] = parseCellId(cell.cellId);
            cell.dropsBeforeFire = dropsBeforeFire(model->aircraft->flightTimeTo(x, y), model->aircraft->roundTripTime(x, y),
                departure, now + cell.timeToFire, maxDrops);
        }
        std::erase_if(facts.cells, [](const CellFacts& cell) { return cell.dropsBeforeFire == 0; });
        return facts;
    }

    void close()
    {
        coordinator->stop();
    }

private:
    //Same, with a forecast that was already run.
    std::vector<std::string> frontTargets(const std::vector<FrontCell>& front) const
    {
        auto [x, y] = model->aircraft->position();
        return model->averageModel->frontTargets(front, x, y, model->aircraft->speed);
    }

    //For a hold: the ignitions forecast during the round trip the aircraft would have flown, to the soonest cell it
    //reaches before the fire (or the soonest cell of all, if it reaches none in time).
    int ignitionsToWaitFor() const
    {
        const auto front = model->averageModel->frontForecast();
        if (front.empty())
        {
            return 1;
        }
        const auto reachable = frontTargets(front);
        const auto [x, y] = parseCellId(reachable.empty() ? front.front().cellId : reachable.front());
        return ignitionsBeforeAskingAgain(front, model->averageModel->time(), model->aircraft->roundTripTime(x, y));
    }

    std::string configFilePath;
    double horizon;
    int cellsPerDecision;
    std::optional<std::pair<double, double>> base;   // aircraft base, see WildfireHybridCoupled
    Weather weather;
    double firstOrderDelay;   // s, see WildfireHybridCoupled
    std::shared_ptr<WildfireHybridCoupled> model;
    std::unique_ptr<cadmium::RootCoordinator> coordinator;
};
