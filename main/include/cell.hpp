//Modified version of work started by Soulier and Tratnik - https://github.com/jsoulier/wildfire_simulator 

#pragma once

#include <cmath>
#include <cfloat>
#include <nlohmann/json.hpp>
#include <cadmium/celldevs/asymm/cell.hpp>
#include <cadmium/celldevs/asymm/config.hpp>
#include <behave/surface.h>
#include <behave/fuelModels.h>
#include "cell_command.hpp"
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

        //   Drop rule (v1): water raises 1-hour dead fuel moisture, no instant extinguish.
        //   depth (kg/m²)   = litres / 900          (30 m cell; 1 mm water = 1 kg/m²)
        //   fuelLoad        = 1-h fuel load of this cell's fuel model (kg/m²)
        //   moistureOneHour = min(35, moistureOneHour + 0.3 * depth / fuelLoad * 100)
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

    double wetFineFuel(const State& s, double litres)const
    {
        const double cellArea   = 900.0;  // m², 30 m cell
        const double absorption = 0.3;
        const double cap        = 35.0;   // %

        FuelModels fuelModels;
        double fuelLoad = fuelModels.getFuelLoadOneHour(s.fuelModelNumber, LoadingUnits::KilogramsPerSquareMeter);
        double depth    = litres / cellArea;
        double wetted   = s.moistureOneHour + absorption * depth / fuelLoad * 100;
        return std::min(cap, wetted);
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
        //Recompute from scratch against the current neighborhood snapshot every time, rather than
        //carrying the previous ignitionTime forward: otherwise, if the one neighbor that set it is
        //later extinguished, this cell keeps counting down to a threat that no longer exists.
        state.ignitionTime = std::numeric_limits<double>::infinity();
        state.willIgnite = false;

        //if it's not yet ignited it should check whether whatever woke the cell will cause it to ignite, or ignite faster than previously calculated
        for (const auto& [neighborId, neighborData]: neighborhood)
        {
            if (!neighborData.state->ignited)   //check if the neighbour is ignited, if not go to the next neighbour
            {
                continue;
            }
            //calculate neighbour distance, direction and elevation change relative to current cell
            double deltaX = state.x - neighborData.state->x;
            double deltaY = state.y - neighborData.state->y;
            double direction = atan2(deltaX, deltaY) * 180.0 / M_PI;
            double distance_btwn = sqrt(pow(deltaX,2) + pow(deltaY,2));
            double elevation_change = state.elevation - neighborData.state->elevation;
            double slope;
            double aspect;
            
            // set aspect for which direction between the two center points is uphill
            if (elevation_change < 0){
                slope = -100*elevation_change/distance_btwn;
                aspect = direction + 180;
            }
            else {
                slope = 100*elevation_change/distance_btwn;
                aspect = direction;
            }

            //Set parameters for the BehavePlus model
            FuelModels fuelModels;
            Surface surface(fuelModels);
            surface.updateSurfaceInputsForTwoFuelModels(
                neighborData.state->fuelModelNumber,
                state.fuelModelNumber,
                state.moistureOneHour, 
                state.moistureTenHour, 
                state.moistureHundredHour, 
                state.moistureLiveHerbaceous, 
                state.moistureLiveWoody, 
                FractionUnits::Percent, 
                neighborData.state->windSpeed,
                SpeedUnits::KilometersPerHour, // windSpeedUnits
                WindHeightInputMode::DirectMidflame, // windHeightInputMode
                neighborData.state->windDirection,
                WindAndSpreadOrientationMode::RelativeToNorth, // windAndSpreadOrientationMode
                50.0, // firstFuelModelCoverage,
                FractionUnits::Percent, // firstFuelModelCoverageUnits
                TwoFuelModelsMethod::Arithmetic, // twoFuelModelMethod
                slope,
                SlopeUnits::Percent, // slopeUnits
                aspect,
                30.0, // canopyCover
                FractionUnits::Percent, // canopyCoverUnits
                10.0, // canopyHeight,
                LengthUnits::Meters, // canopyHeightUnits,
                40.0, // crownRatio,
                FractionUnits::Percent // crownRatioUnits
            );
            //Calculate the spread rate
            surface.doSurfaceRunInDirectionOfInterest(direction, SurfaceFireSpreadDirectionMode::FromIgnitionPoint);
            const double spreadRate = surface.getSpreadRateInDirectionOfInterest(SpeedUnits::MetersPerSecond);
            
            //If the spread rate is not high enough, ignore it
            if (spreadRate < DBL_EPSILON || spreadRate != spreadRate)
            {
                continue;
            }
            
            //Calculate how long it will take to spread to this cell
            const double timeToWait = distance_btwn / spreadRate;

            //If the fire is going to spread from another cell faster, then keep that ignition time, recalculate the TA
            if(state.ignitionTime < this->clock + timeToWait){
                state.sigma = std::max(state.ignitionTime - this->clock, 0.0);
                continue;
            }
            //calculate new ignition time, set the spread rate and direction
            state.ignitionTime =  this->clock + timeToWait;
            state.rateOfSpread = spreadRate;
            
            //make the direction more readable for the log
            if (direction<0){
                direction = 360+direction;
            }
            state.spreadDir = (int)direction;
            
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
