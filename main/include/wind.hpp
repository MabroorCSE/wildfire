#pragma once

#include <behave/windAdjustmentFactor.h>
#include "fuel_table.hpp"
#include "state.hpp"
#include "weather.hpp"

//Wind is weaker near the flames than at the 10 m height where stations measure it. Cells hold the wind near the flames
//(State::windSpeed, used by the fire spread); drying needs the 10 m wind.

//Tree cover assumed everywhere, same values as the spread calculation (spread.hpp).
inline constexpr double canopyCoverFraction = 0.30;
inline constexpr double canopyHeightFeet = 10.0 / 0.3048;
inline constexpr double crownRatioFraction = 0.40;

//Wind near the flames / wind at 10 m, for a fuel model (Andrews 2012, as computed by BehavePlus). 0 if nothing can burn.
inline double flameWindRatio(int fuelModelNumber)
{
    constexpr double tenMetresToTwentyFeet = 1.0 / 1.15;   // Turner & Lawson 1978, in Andrews 2012
    const FuelModels& fuelModels = standardFuelModels();
    const double depth = fuelModels.getFuelbedDepth(fuelModelNumber, LengthUnits::Feet);
    if (depth <= 0.0)
    {
        return 0.0;
    }
    WindAjustmentFactor factor;
    return tenMetresToTwentyFeet
         * factor.calculateWindAdjustmentFactorWithCrownRatio(canopyCoverFraction, canopyHeightFeet, crownRatioFraction, depth);
}

//10 m wind (km/h) above a cell, from its wind near the flames.
inline double windAt10m(const State& s)
{
    const double ratio = flameWindRatio(s.fuelModelNumber);
    return ratio > 0.0 ? s.windSpeed / ratio : s.windSpeed;
}

//Gives a cell the wind of `weather`, where it is set.
inline void applyWind(State& s, const Weather& weather)
{
    if (weather.windSpeed10m)
    {
        s.windSpeed = *weather.windSpeed10m * flameWindRatio(s.fuelModelNumber);
    }
    if (weather.windDirection)
    {
        s.windDirection = *weather.windDirection;
    }
}
