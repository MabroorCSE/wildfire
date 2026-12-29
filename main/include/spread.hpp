#pragma once

#include <array>
#include <cfloat>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <behave/surface.h>
#include "fuel_table.hpp"
#include "state.hpp"

//How fire spreads from one burning cell into a neighbouring cell.
struct Spread
{
    double rate;        // m/s; 0 if the fire cannot spread this way
    double distance;    // m, centre to centre
    double direction;   // degrees from north, -180 to 180, pointing from `from` to `to`
};

//The fire model itself: call spreadBetween (below), which remembers the answers. BehavePlus (Rothermel) surface spread rate from a burning cell `from` into
//cell `to`, using the wind of the burning cell and the fuel and moisture of the receiving cell.
//Used by Cell::localComputation (when to ignite) and can be called by the RL side to forecast spread.
//Swapping the fire model (e.g. Canadian FBP) means rewriting this function, and listing its inputs in spreadInputs.
inline Spread computeSpread(const State& from, const State& to)
{
    //distance, direction and elevation change from the burning cell to this one
    const double deltaX = to.x - from.x;
    const double deltaY = to.y - from.y;
    const double direction = atan2(deltaX, deltaY) * 180.0 / M_PI;
    const double distance = sqrt(pow(deltaX, 2) + pow(deltaY, 2));
    const double elevationChange = to.elevation - from.elevation;
    double slope;
    double aspect;

    //aspect = the compass direction the slope faces, i.e. downhill (BehavePlus: max slope spread is at aspect + 180)
    if (elevationChange < 0)
    {
        slope = -100 * elevationChange / distance;
        aspect = direction;          // going downhill: the slope faces the way we are going
    }
    else
    {
        slope = 100 * elevationChange / distance;
        aspect = direction + 180;    // going uphill: the slope faces back toward the burning cell
    }

    const FuelModels& fuelModels = standardFuelModels();
    Surface surface(fuelModels);
    surface.updateSurfaceInputsForTwoFuelModels(
        from.fuelModelNumber,
        to.fuelModelNumber,
        to.moistureOneHour,
        to.moistureTenHour,
        to.moistureHundredHour,
        to.moistureLiveHerbaceous,
        to.moistureLiveWoody,
        FractionUnits::Percent,
        from.windSpeed,
        SpeedUnits::KilometersPerHour,               // windSpeedUnits
        WindHeightInputMode::DirectMidflame,         // windHeightInputMode
        from.windDirection,
        WindAndSpreadOrientationMode::RelativeToNorth,
        50.0,                                        // firstFuelModelCoverage
        FractionUnits::Percent,                      // firstFuelModelCoverageUnits
        TwoFuelModelsMethod::Arithmetic,
        slope,
        SlopeUnits::Percent,
        aspect,
        30.0,                                        // canopyCover
        FractionUnits::Percent,
        10.0,                                        // canopyHeight
        LengthUnits::Meters,
        40.0,                                        // crownRatio
        FractionUnits::Percent
    );
    surface.doSurfaceRunInDirectionOfInterest(direction, SurfaceFireSpreadDirectionMode::FromIgnitionPoint);
    double rate = surface.getSpreadRateInDirectionOfInterest(SpeedUnits::MetersPerSecond);

    //too slow to matter, or NaN (rate != rate is only true for NaN): no spread
    if (rate < DBL_EPSILON || rate != rate)
    {
        rate = 0.0;
    }
    return {rate, distance, direction};
}

//Everything that computeSpread reads. If it starts to read something else, add that here, or old answers would be reused wrongly.
using SpreadInputs = std::array<double, 12>;

inline SpreadInputs spreadInputs(const State& from, const State& to)
{
    return {double(to.x) - from.x, double(to.y) - from.y, to.elevation - from.elevation,
        double(from.fuelModelNumber), from.windSpeed, from.windDirection,
        double(to.fuelModelNumber), to.moistureOneHour, to.moistureTenHour, to.moistureHundredHour, to.moistureLiveHerbaceous, to.moistureLiveWoody};
}

struct SpreadInputsHash
{
    size_t operator()(const SpreadInputs& inputs) const
    {
        size_t hash = 0;
        for (const double value : inputs)
        {
            hash = hash * 1099511628211ULL + std::hash<double>()(value);
            hash ^= hash >> 32;
        }
        return hash;
    }
};

//computeSpread with a memory. The same inputs always give the same answer, and the forecasts ask the same questions thousands
//of times, so each one is worked out once. Reused only if every input is exactly equal, so no result changes.
inline Spread spreadBetween(const State& from, const State& to)
{
    constexpr size_t maxRemembered = 30'000;   // then start again, so that memory stays small (about 5 MB); a bigger one was no faster
    static thread_local std::unordered_map<SpreadInputs, Spread, SpreadInputsHash> remembered;
    const SpreadInputs inputs = spreadInputs(from, to);
    const auto it = remembered.find(inputs);
    if (it != remembered.end())
    {
        return it->second;
    }
    if (remembered.size() >= maxRemembered)
    {
        remembered.clear();
    }
    return remembered[inputs] = computeSpread(from, to);
}
