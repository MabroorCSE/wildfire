#pragma once

#include <behave/fuelModels.h>

//BehavePlus's table of standard fuel models. Building it takes about 10 times longer than one spread calculation, so it is built
//once, at the first call, and only read after that (const). It holds fixed reference data, no simulation state.
inline const FuelModels& standardFuelModels()
{
    static const FuelModels table;
    return table;
}
