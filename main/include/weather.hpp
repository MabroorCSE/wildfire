#pragma once

#include <optional>

//The weather of a fire, in the form a weather station reports it. Knows nothing about cells, maps or the fire model, so
//any source can fill it in: a test value, a station record, ...
struct Weather
{
    //Defaults: an average fire spread day in Ontario, early afternoon (Podur & Wotton 2011, Table 1). Same table: 12.8 km/h wind.
    double temperature = 22.5;               // °C
    double relativeHumidity = 52.0;          // %
    std::optional<double> windSpeed10m;      // km/h, 10 m above open ground; not given = keep each cell's wind from the map
    std::optional<double> windDirection;     // degrees from north, where the wind comes FROM; not given = same
};
