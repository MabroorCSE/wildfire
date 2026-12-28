#pragma once

#include <cfloat>
#include <cmath>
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

//Fire physics in one place: BehavePlus (Rothermel) surface spread rate from a burning cell `from` into
//cell `to`, using the wind of the burning cell and the fuel and moisture of the receiving cell.
//Used by Cell::localComputation (when to ignite) and can be called by the RL side to forecast spread.
//Swapping the fire model (e.g. Canadian FBP) means rewriting this function.
inline Spread spreadBetween(const State& from, const State& to)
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
