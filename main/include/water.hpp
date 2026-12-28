#pragma once

#include <algorithm>
#include <cmath>
#include "fuel_table.hpp"
#include "state.hpp"

//Returns a cell's new 1-hour moisture (%) after `litres` of water land on it (cellArea in m²).
//Used by the cell (cell.hpp) and by the RL side's copy of the cell (average_atomic.hpp), so the front forecast sees drops.
inline double wetFineFuel(const State& s, double litres, double cellArea)
{
    const double interceptionMm = 0.5;     // mm, the canopy catches the first 0.5 mm
    const double ffmcFuelLoad   = 0.25;    // kg/m², fine-fuel load FFMC was calibrated on
    const double maxMoisture    = 250.0;   // %, FFMC upper limit

    const FuelModels& fuelModels = standardFuelModels();
    double fuelLoad = fuelModels.getFuelLoadOneHour(s.fuelModelNumber, LoadingUnits::KilogramsPerSquareMeter);
    if (fuelLoad <= 0.0) return s.moistureOneHour;     // non-burnable fuel (no 1-h load): nothing to wet

    double depth = litres / cellArea;                  // mm  (d = V/A; 1 L on 1 m² = 1 mm)
    double rf    = depth - interceptionMm;             // rain that gets past the canopy
    if (rf <= 0.0) return s.moistureOneHour;           // too little water to reach the fuel

    double m0 = s.moistureOneHour;
    double dm = 42.5 * rf * std::exp(-100.0 / (251.0 - m0))
                * (1.0 - std::exp(-6.93 / rf));        // FFMC rain-wetting rise (published constants)
    dm *= ffmcFuelLoad / fuelLoad;                     // scale to this fuel's 1-h load
    return std::min(maxMoisture, m0 + dm);             // the m0 > 150 term is left out; we start far below that
}
