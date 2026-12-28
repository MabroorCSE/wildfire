//Modified version of work started by Soulier and Tratnik - https://github.com/jsoulier/wildfire_simulator 

#pragma once

#include <cmath>
#include <nlohmann/json.hpp>
#include <cadmium/celldevs/asymm/cell.hpp>
#include <cadmium/celldevs/asymm/config.hpp>
#include <behave/surface.h>
#include <behave/fuelModels.h>
#include "burnout.hpp"
#include "cell_command.hpp"
#include "drying.hpp"
#include "fire_progress.hpp"
#include "spread.hpp"
#include "water.hpp"
#include "state.hpp"

class Cell : public cadmium::celldevs::AsymmCell<State, double>
{
public:
    cadmium::Port<CellCommand> commandIn;
    Weather weather;   // drives drying; set by WildfireHybridCoupled
    double cellArea = 0.0;   // m², set by WildfireHybridCoupled from the map

    Cell(const std::string& id, const std::shared_ptr<const cadmium::celldevs::AsymmCellConfig<State, double>>& config)
        : cadmium::celldevs::AsymmCell<State, double>(id, config)
    {
        commandIn = addInPort<CellCommand>("commandIn");
    }

    void externalTransition(double e) override
    {
        this->clock += e;
        this->sigma -= e;

        //   Work on a copy, so that the comparison below sees moisture changes too.
        //   Dry first, then wet: a drop lands on the current moisture, not on the one left by the last drop.
        State nextState = state;
        dryToNow(nextState, this->clock, weather);

        //   Drop rule: water raises 1-hour dead fuel moisture, no instant extinguish.
        //   FFMC rain-wetting (Van Wagner & Pickett 1985), scaled from 0.25 kg/m² to this fuel's 1-h load.
        //   See wetFineFuel() in water.hpp.
        for (const CellCommand& cmd : commandIn->getBag())
        {
            if (cmd.targetCellId == this->id)
            {
                nextState.moistureOneHour = wetFineFuel(nextState, cmd.litresDropped, cellArea);
            }
        }

        for (const auto& msg : this->inputNeighborhood->getBag())
        {
            this->neighborhood.at(msg->cellId).state = msg->state;
        }

        nextState = localComputation(nextState, this->neighborhood);
        if (nextState != state)
        {
            this->outputQueue->addToQueue(nextState, this->clock + outputDelay(nextState));
            this->sigma = this->outputQueue->nextTime() - this->clock;
        }
        state = nextState;
    }

    [[nodiscard]] State localComputation(State state, const std::unordered_map<
        std::string, cadmium::celldevs::NeighborData<State, double>>& neighborhood) const override
    {
        //If the cell has already ignited, all that is left is to burn out
        if (state.ignited)
        {
            return burn(state, neighborhood);
        }
        //When it reaches the ignition time it needs to change to ignited and tell its neighbours immediately
        if (state.ignitionTime <= this->clock){
            state.ignited = true;
            return burn(state, neighborhood);
        }
        //A later fire starts here by itself, whatever the neighbours do. The small margin is for rounding of the clock.
        if (state.startTime <= this->clock + 1e-6)
        {
            state.ignited = true;
            state.ignitionTime = this->clock;
            return burn(state, neighborhood);
        }
        //Recompute from scratch against the current neighborhood every time, rather than carrying the
        //previous ignitionTime forward, so a change (e.g. a drop that wets this cell) is taken into account.
        //The time still counts from each neighbour's own ignition (below), so a recompute does not restart it.
        state.ignitionTime = std::numeric_limits<double>::infinity();
        state.willIgnite = false;
        bool hasBurningNeighbour = false;

        //if it's not yet ignited it should check whether whatever woke the cell will cause it to ignite, or ignite faster than previously calculated
        for (const auto& [neighborId, neighborData]: neighborhood)
        {
            if (!isBurning(*neighborData.state, this->clock))   //not ignited yet, or burnt out: go to the next neighbour
            {
                continue;
            }
            hasBurningNeighbour = true;
            //spread rate, distance and direction from this burning neighbour (fire physics in spread.hpp)
            const Spread spread = spreadBetween(*neighborData.state, state);

            //Bank how far this neighbour's fire has come at the old rate, then switch to the current rate
            //(fire_progress.hpp). Done even when the rate is now 0, so the distance so far is kept.
            //The trip starts at the neighbour's ignition; cells that start ignited have ignitionTime = 0 (state.hpp).
            const FireProgress& progress = updateProgress(state, neighborId, neighborData.state->ignitionTime,
                spread.rate, this->clock);
            if (spread.rate == 0.0)
            {
                continue;
            }

            //Only the distance still left is travelled at the current rate, so a drop slows the rest of the
            //trip, not the part already covered. Clamped to now as a safety net.
            const double candidateIgnitionTime = std::max(this->clock, arrivalTime(progress, spread.distance, spread.rate));

            //At this rate the neighbour burns out before its fire gets here. (If this cell is drying, a later
            //re-check may still find a rate that is fast enough.)
            if (candidateIgnitionTime > neighborData.state->burnoutTime)
            {
                continue;
            }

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
        //A wet cell next to the fire wakes up again soon, because its spread rate rises as it dries (even from 0).
        //The wake-up is the cell's own output message, which it also receives as a member of its neighbourhood.
        if (hasBurningNeighbour && isStillDrying(state, weather))
        {
            state.sigma = std::min(state.sigma, dryingRecheckInterval);
        }
        //Wake up in time for a fire that starts here later (infinity if there is none).
        state.sigma = std::min(state.sigma, state.startTime - this->clock);
        return state;
    }

    //Next step of an ignited cell: set its burnout time and tell the neighbours, wait for it, then tell them it burnt out.
    //Cells that start ignited get their burnout time at the first wake-up (t = 0).
    [[nodiscard]] State burn(State state, const std::unordered_map<
        std::string, cadmium::celldevs::NeighborData<State, double>>& neighborhood) const
    {
        if (state.burnedOut)
        {
            state.sigma = std::numeric_limits<double>::infinity();
        }
        else if (state.burnoutTime == std::numeric_limits<double>::infinity())
        {
            state.burnoutTime = state.ignitionTime + burnDuration(state, neighborhood, equilibriumMoisture(weather));
            state.sigma = 0.0;
        }
        else if (this->clock >= state.burnoutTime)
        {
            state.burnedOut = true;
            state.sigma = 0.0;
        }
        else
        {
            state.sigma = state.burnoutTime - this->clock;
        }
        return state;
    }

    //return sigma as output delay
    [[nodiscard]] double outputDelay(const State& state) const override
    {
        return state.sigma;
    }
};
