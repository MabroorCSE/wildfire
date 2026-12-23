#pragma once

#include <cmath>
#include "state.hpp"

//Weather used by the drying equations. The defaults are a hot, dry fire day: at 30 °C, 17 % humidity gives an
//equilibrium moisture of about 5 %, the 1-h moisture every cell starts at (state.hpp).
struct Weather
{
    double temperature = 30.0;       // °C
    double relativeHumidity = 17.0;  // %
    double windSpeed = 6.0;          // km/h
};

//s, how often a wet cell next to the fire updates its moisture and spread rate. Shared by the cell and the forecast.
inline constexpr double dryingRecheckInterval = 600.0;

//Moisture (%) that wet fine fuel dries down to in this weather (E_d, Van Wagner & Pickett 1985).
inline double equilibriumMoisture(const Weather& w)
{
    const double H = w.relativeHumidity;
    return 0.942 * std::pow(H, 0.679)
         + 11.0 * std::exp((H - 100.0) / 10.0)
         + 0.18 * (21.1 - w.temperature) * (1.0 - std::exp(-0.115 * H));
}

//Drying time constant tau in SECONDS: the time to lose about 63 % of the extra moisture (hourly FFMC rate).
inline double dryingTimeConstant(const Weather& w)
{
    const double h  = w.relativeHumidity / 100.0;
    const double k0 = 0.424 * (1.0 - std::pow(h, 1.7))
                    + 0.0694 * std::sqrt(w.windSpeed) * (1.0 - std::pow(h, 8.0));
    const double kd = 0.0579 * k0 * std::exp(0.0365 * w.temperature);   // per hour, base 10
    return 3600.0 / (kd * std::log(10.0));                              // ln 10: base 10 -> base e
}

//Moisture (%) after `elapsed` seconds of drying, starting from `moisture`. Not scaled by fuel load (assumption).
//Drying only: fuel already at or below equilibrium is returned unchanged.
inline double driedMoisture(double moisture, double elapsed, const Weather& w)
{
    const double Ed = equilibriumMoisture(w);
    if (moisture <= Ed) return moisture;
    return Ed + (moisture - Ed) * std::exp(-elapsed / dryingTimeConstant(w));
}

//Brings a cell's 1-hour moisture up to date: dries it for the time since its last update.
inline void dryToNow(State& s, double now, const Weather& w)
{
    s.moistureOneHour = driedMoisture(s.moistureOneHour, now - s.lastMoistureUpdate, w);
    s.lastMoistureUpdate = now;
}

//Whether the cell still has enough extra water for drying to matter. Drying only approaches equilibrium and never
//reaches it, so the last 0.1 point is ignored; otherwise a cell would be re-checked forever.
inline bool isStillDrying(const State& s, const Weather& w)
{
    return s.moistureOneHour > equilibriumMoisture(w) + 0.1;
}
