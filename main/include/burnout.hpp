#pragma once

#include <algorithm>
#include <limits>
#include <string>
#include <unordered_map>
#include <behave/surface.h>
#include <cadmium/celldevs/core/utility.hpp>
#include "fuel_table.hpp"
#include "spread.hpp"
#include "state.hpp"

//Scales the burn duration (1 = the rule below). For sensitivity tests, e.g. 0.5 and 2.
inline constexpr double burnDurationScale = 1.0;

//Whether the fire in `s` can still spread at time `now`: it has ignited and has not burnt out yet.
inline bool isBurning(const State& s, double now)
{
    return s.ignited && now < s.burnoutTime;
}

//Time (s) the flames last at one point of this fuel (BehavePlus residence time). Depends only on the fuel model,
//so the wind and slope passed here do not matter.
inline double residenceTime(const State& s)
{
    const FuelModels& fuelModels = standardFuelModels();
    Surface surface(fuelModels);
    surface.updateSurfaceInputs(s.fuelModelNumber, s.moistureOneHour, s.moistureTenHour, s.moistureHundredHour,
        s.moistureLiveHerbaceous, s.moistureLiveWoody, FractionUnits::Percent,
        s.windSpeed, SpeedUnits::KilometersPerHour, WindHeightInputMode::DirectMidflame, s.windDirection,
        WindAndSpreadOrientationMode::RelativeToNorth, 0.0, SlopeUnits::Percent, 0.0,
        30.0, FractionUnits::Percent, 10.0, LengthUnits::Meters, 40.0, FractionUnits::Percent);
    surface.doSurfaceRunInDirectionOfMaxSpread();
    return surface.getResidenceTime(TimeUnits::Seconds);
}

//How long (s) a cell burns: until its fire has had time to reach the slowest neighbour (the rule of Dahmani, Hamri &
//Driouche 2020, arXiv:2009.00695), plus the residence time so that this neighbour ignites before the cell dies.
//The neighbours are taken as DRY (our choice): water on a neighbour must not make this cell burn longer.
//`neighborhood` = the cell's Cell-DEVS neighbourhood, which includes the cell itself.
//`dryMoisture` = 1-hour moisture (%) of fuel that got no water.
inline double burnDuration(const State& cell, const std::unordered_map<std::string,
    cadmium::celldevs::NeighborData<State, double>>& neighborhood, double dryMoisture)
{
    double slowest = 0.0;
    for (const auto& [neighborId, neighborData] : neighborhood)
    {
        State neighbour = *neighborData.state;
        if (neighbour.x == cell.x && neighbour.y == cell.y)
        {
            continue;   // itself
        }
        neighbour.moistureOneHour = std::min(neighbour.moistureOneHour, dryMoisture);
        const Spread spread = spreadBetween(cell, neighbour);
        if (spread.rate > 0.0)
        {
            slowest = std::max(slowest, spread.distance / spread.rate);
        }
    }
    return burnDurationScale * (slowest + residenceTime(cell));
}
