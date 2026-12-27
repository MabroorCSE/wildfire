#pragma once

#include <memory>
#include <optional>
#include <string>
#include <cadmium/core/modeling/coupled.hpp>
#include <cadmium/celldevs/asymm/coupled.hpp>
#include "average_atomic.hpp"
#include "cell.hpp"
#include "state.hpp"
#include "aircraft.hpp"

inline std::shared_ptr<cadmium::celldevs::AsymmCell<State, double>> addWildfireCell(
    const std::string& cellId, const std::shared_ptr<const cadmium::celldevs::AsymmCellConfig<State, double>>& cellConfig)
{
    return std::make_shared<Cell>(cellId, cellConfig);
}

//Reads every cell's neighbour ids (itself excluded) from the built Cell-DEVS grid, for the front forecast.
//Sorted, so runs are repeatable.
inline NeighbourIds readNeighbourIds(cadmium::Coupled& grid)
{
    NeighbourIds neighbourIds;
    for (const auto& [name, component] : grid.getComponents())
    {
        auto cell = std::dynamic_pointer_cast<Cell>(component);
        if (cell == nullptr)
        {
            continue;
        }
        std::vector<std::string>& ids = neighbourIds[cell->getId()];
        for (const auto& [neighbourId, data] : cell->getNeighborhood())
        {
            if (neighbourId != cell->getId())
            {
                ids.push_back(neighbourId);
            }
        }
        std::sort(ids.begin(), ids.end());
    }
    return neighbourIds;
}

//Tells every cell its ground area, which turns litres into mm of water, and the weather, which dries it.
inline void setConditions(cadmium::Coupled& grid, double cellArea, const Weather& weather)
{
    for (const auto& [name, component] : grid.getComponents())
    {
        if (auto cell = std::dynamic_pointer_cast<Cell>(component))
        {
            cell->cellArea = cellArea;
            cell->weather = weather;
        }
    }
}

//The fire grid read from a map file. `weather` sets every cell's wind (or the map's own is kept, if not given) and its
//starting dead fuel moistures (1-, 10- and 100-hour).
class WildfireGrid : public cadmium::celldevs::AsymmCellDEVSCoupled<State, double>
{
public:
    WildfireGrid(const std::string& id, const std::string& configFilePath, const Weather& weather)
        : cadmium::celldevs::AsymmCellDEVSCoupled<State, double>(id, addWildfireCell, configFilePath), weather(weather) {}

    //Called for each cell while the map loads; changing the wind here means the cell starts with it.
    std::shared_ptr<cadmium::celldevs::CellConfig<std::string, State, double>> loadCellConfig(
        const std::string& configId, const nlohmann::json& cellConfig) const override
    {
        auto config = AsymmCellDEVSCoupled::loadCellConfig(configId, cellConfig);
        applyWind(config->state, weather);
        config->state.moistureOneHour = equilibriumMoisture(weather);   // fuel that has settled in this weather
        //Thicker fuel holds a bit more water: 1-hour value + 1 and + 2 points (NWCG PMS 437, Dead Fuel Moisture Content:
        //add 1-2 % for 10-hour and 2-4 % for 100-hour). Constant during a fire: drops and drying only change the 1-hour one.
        config->state.moistureTenHour = config->state.moistureOneHour + 1.0;
        config->state.moistureHundredHour = config->state.moistureOneHour + 2.0;
        return config;
    }

private:
    Weather weather;
};

//Hybrid DEVS/Cell-DEVS coupled model: the wildfire Cell-DEVS grid, the RL-side AverageAtomic
//(percent on fire, reward, orders) and one Aircraft. Orders go RL -> aircraft -> cells, so a drop
//reaches its target cell only after the flight time. The aircraft's readyOut (end of refill) is the RL side's
//decision point: decisions are event-driven, there is no fixed step.
class WildfireHybridCoupled : public cadmium::Coupled
{
public:
    static constexpr const char* wildfireId = "wildfire";
    static constexpr const char* averageModelId = "percentIgnited";
    static constexpr const char* aircraftId = "aircraft";

    std::shared_ptr<AverageAtomic> averageModel;
    std::shared_ptr<Aircraft> aircraft;

    //base = where the aircraft refills (x, y) in the map's metres; if not given, 2 km east of the middle of the map (FTTN 15
    //suggests adding a filling point when the average distance passes 2 km).
    //firstOrderDelay = s from ignition until the aircraft can get its first order (detection, report, getting there).
    //Aircraft: a Bell 212 with a belly tank (NRCan guide GLC-X-35): 1400 L; refill + drop take 108 s in total (1.8 min,
    //Table 7-1), of which the drop is 1400 L / 500 L/s = 2.8 s (flow rate estimated). Speed: 50 m/s, the guide says about 51.
    WildfireHybridCoupled(const std::string& id, const std::string& configFilePath, double horizon = 72000.0, int cellsPerDecision = 1, std::optional<std::pair<double, double>> base = std::nullopt, const Weather& weather = Weather(), double firstOrderDelay = 0.0, double tankSize = 1400, double flowRate = 500, double refillTime = 105.2)
        : cadmium::Coupled(id)
    {
        auto wildfire = std::make_shared<WildfireGrid>(wildfireId, configFilePath, weather);
        wildfire->buildModel();
        addComponent(wildfire);

        const NeighbourIds neighbourIds = readNeighbourIds(*wildfire);
        setConditions(*wildfire, cellAreaOf(neighbourIds), weather);
        const auto [baseX, baseY] = base.value_or(baseEastOfCentre(neighbourIds, 2000.0));

        averageModel = std::make_shared<AverageAtomic>(averageModelId, neighbourIds, horizon, cellsPerDecision, firstOrderDelay);
        averageModel->weather = weather;
        aircraft = std::make_shared<Aircraft>(aircraftId, baseX, baseY, tankSize, flowRate, refillTime);
        
        addComponent(averageModel);
        addComponent(aircraft);

        addIC(wildfireId, "cellStateOut", averageModelId, "cellStateIn");
        addIC(averageModelId, "cellCommandOut", aircraftId, "orderIn");
        addIC(aircraftId, "cellCommandOut", wildfireId, "cellCommandIn");
        addIC(aircraftId, "readyOut", averageModelId, "readyIn");
        addIC(aircraftId, "cellCommandOut", averageModelId, "dropIn");

    }
};
