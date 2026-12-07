//Modified version of work started by Soulier and Tratnik - https://github.com/jsoulier/wildfire_simulator 

#pragma once

#include <cmath>
#include <nlohmann/json.hpp>
#include <cadmium/celldevs/asymm/cell.hpp>
#include <cadmium/celldevs/asymm/config.hpp>
#include <behave/surface.h>
#include <behave/fuelModels.h>
#include "cell_command.hpp"
#include "spread.hpp"
#include "state.hpp"

class Cell : public cadmium::celldevs::AsymmCell<State, double>
{
public:
    cadmium::Port<CellCommand> commandIn;

    Cell(const std::string& id, const std::shared_ptr<const cadmium::celldevs::AsymmCellConfig<State, double>>& config)
        : cadmium::celldevs::AsymmCell<State, double>(id, config)
    {
        commandIn = addInPort<CellCommand>("commandIn");
    }

    void externalTransition(double e) override
    {
        this->clock += e;
        this->sigma -= e;

        //   Drop rule: water raises 1-hour dead fuel moisture, no instant extinguish.
        //   FFMC rain-wetting (Van Wagner & Pickett 1985), scaled from 0.25 kg/m² to this fuel's 1-h load.
        //   See wetFineFuel() below.
        for (const CellCommand& cmd : commandIn->getBag())
        {
            if (cmd.targetCellId == this->id)
            {
                state.moistureOneHour = wetFineFuel(state, cmd.litresDropped);
            }
        }

        for (const auto& msg : this->inputNeighborhood->getBag())
        {
            this->neighborhood.at(msg->cellId).state = msg->state;
        }

        State nextState = localComputation(state, this->neighborhood);
        if (nextState != state)
        {
            this->outputQueue->addToQueue(nextState, this->clock + outputDelay(nextState));
            this->sigma = this->outputQueue->nextTime() - this->clock;
        }
        state = nextState;
    }

    //Returns the cell's new 1-hour moisture (%) after `litres` of water land on it.
    double wetFineFuel(const State& s, double litres) const
    {
        const double cellArea       = 900.0;   // m², 30 m cell
        const double interceptionMm = 0.5;     // mm, the canopy catches the first 0.5 mm
        const double ffmcFuelLoad   = 0.25;    // kg/m², fine-fuel load FFMC was calibrated on
        const double maxMoisture    = 250.0;   // %, FFMC upper limit

        FuelModels fuelModels;
        double fuelLoad = fuelModels.getFuelLoadOneHour(s.fuelModelNumber, LoadingUnits::KilogramsPerSquareMeter);
        if (fuelLoad <= 0.0) return s.moistureOneHour;     // non-burnable fuel (no 1-h load): nothing to wet

        double depth = litres / cellArea;                  // mm  (d = V/A; 1 L on 1 m² = 1 mm)
        double rf    = depth - interceptionMm;             // rain that gets past the canopy
        if (rf <= 0.0) return s.moistureOneHour;           // too little water to reach the fuel

        double m0 = s.moistureOneHour;
        double dm = 42.5 * rf * std::exp(-100.0 / (251.0 - m0))
                    * (1.0 - std::exp(-6.93 / rf));        // FFMC rain-wetting rise (published constants)
        dm *= ffmcFuelLoad / fuelLoad;                     // scale to this fuel's 1-h load
        return std::min(maxMoisture, m0 + dm);             // the m0 > 150 term is left out; we start at 5 %
    }

    [[nodiscard]] State localComputation(State state, const std::unordered_map<
        std::string, cadmium::celldevs::NeighborData<State, double>>& neighborhood) const override
    {
        //If the cell has already ignited, it has already told its neightbours and it can passivate
        if (state.ignited)
        {
            state.sigma = std::numeric_limits<double>::infinity();
            return state;
        }
        //When it reaches the ignition time it needs to change to ignited and tell its neighbours immediately
        if (state.ignitionTime <= this->clock){
            state.ignited = true;
            state.sigma = 0.0;
            return state;
        }
        //Recompute from scratch against the current neighborhood every time, rather than carrying the
        //previous ignitionTime forward, so a change (e.g. a drop that wets this cell) is taken into account.
        //The time still counts from each neighbour's own ignition (below), so a recompute does not restart it.
        state.ignitionTime = std::numeric_limits<double>::infinity();
        state.willIgnite = false;

        //if it's not yet ignited it should check whether whatever woke the cell will cause it to ignite, or ignite faster than previously calculated
        for (const auto& [neighborId, neighborData]: neighborhood)
        {
            if (!neighborData.state->ignited)   //check if the neighbour is ignited, if not go to the next neighbour
            {
                continue;
            }
            //spread rate, distance and direction from this burning neighbour (fire physics in spread.hpp)
            const Spread spread = spreadBetween(*neighborData.state, state);
            if (spread.rate == 0.0)
            {
                continue;
            }

            //Calculate how long it will take to spread to this cell
            const double timeToWait = spread.distance / spread.rate;

            //Count from when the neighbour ignited, not from now, so a wake-up (a drop, another neighbour
            //igniting) does not restart the wait. Cells that start ignited have ignitionTime = 0 (state.hpp).
            //Clamped to now: if a later wake-up gives a shorter wait, the sum can fall in the past (negative sigma).
            const double candidateIgnitionTime = std::max(this->clock, neighborData.state->ignitionTime + timeToWait);

            //If the fire is going to spread from another cell faster, then keep that ignition time, recalculate the TA
            if (state.ignitionTime < candidateIgnitionTime)
            {
                state.sigma = std::max(state.ignitionTime - this->clock, 0.0);
                continue;
            }
            //calculate new ignition time, set the spread rate and direction
            state.ignitionTime = candidateIgnitionTime;
            state.rateOfSpread = spread.rate;

            //direction as 0-360 degrees, easier to read in the log
            state.spreadDir = (int)(spread.direction < 0 ? 360 + spread.direction : spread.direction);

            //set the cell to waiting to ignite mode
            state.willIgnite = true;
            //passivate until ignition time
            state.sigma = std::max(state.ignitionTime - this->clock, 0.0);
        }
        if (!state.willIgnite)
        {
            state.sigma = std::numeric_limits<double>::infinity();
        }
        return state;
    }
    //return sigma as output delay
    [[nodiscard]] double outputDelay(const State& state) const override
    {
        return state.sigma;
    }
};
