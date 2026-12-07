#pragma once

#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include <cadmium/core/simulation/root_coordinator.hpp>
#include "hybrid_coupled.hpp"

//Step-by-step driver for the hybrid model, used by the pybind11 bindings (python/wildfire_env.cpp).
//Event-driven: one step runs the simulation one event at a time until the next decision point (the aircraft
//reports ready) or the horizon. So a step lasts one aircraft round trip, not a fixed time.
class WildfireEnvironment
{
public:
    explicit WildfireEnvironment(std::string configFilePath, double horizon = 72000.0, int cellsPerDecision = 1)
        : configFilePath(std::move(configFilePath)), horizon(horizon), cellsPerDecision(cellsPerDecision)
    {
        reset();
    }

    double reset()
    {
        model = std::make_shared<WildfireHybridCoupled>("wildfireEnv", configFilePath, horizon, cellsPerDecision);
        coordinator = std::make_unique<cadmium::RootCoordinator>(model);
        coordinator->start();
        //Run the t = 0 events (every cell publishes its start state) but stop before the first dispatch,
        //so the first decision sees the fire.
        coordinator->simulate(AverageAtomic::dispatchDelay / 2);
        return model->averageModel->lastPercentIgnited();
    }

    //targetCellIds: cells to drop on (0 to N), empty means no order. Runs until the next decision point
    //(the dispatch has gone out and the aircraft is ready again) or the horizon.
    //Returns (% burned, reward since the last decision point, done).
    std::tuple<double, double, bool> step(std::vector<std::string> targetCellIds)
    {
        const auto& average = *model->averageModel;
        average.requestActions(targetCellIds);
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
        auto [x, y] = model->aircraft->position();
        return model->averageModel->frontTargets(x, y, model->aircraft->speed);
    }

    void close()
    {
        coordinator->stop();
    }

private:
    std::string configFilePath;
    double horizon;
    int cellsPerDecision;
    std::shared_ptr<WildfireHybridCoupled> model;
    std::unique_ptr<cadmium::RootCoordinator> coordinator;
};
