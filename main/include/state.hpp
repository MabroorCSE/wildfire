//Modified version of work started by Soulier and Tratnik - https://github.com/jsoulier/wildfire_simulator 

#pragma once

#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <behave/surface.h>
#include <behave/fuelModels.h>
#include <nlohmann/json.hpp>

//How far the fire from one burning neighbour has travelled toward this cell.
//covered is banked at the old rate each time the rate changes, so only the remaining distance uses the new rate.
struct FireProgress
{
    double covered = 0.0;     //metres already travelled
    double rate = 0.0;        //metres per second since lastUpdate
    double lastUpdate = 0.0;  //simulation time (s) when covered and rate were last set
};

struct State
{
    int fuelModelNumber;
    double windDirection;
    double windSpeed;
    double elevation;
    int x;
    int y;
    double startTime;     //simulation time (s) at which a fire starts in this cell by itself (a later fire); inf = never
    double reportDelay;   //s from startTime until the aircraft hears about that fire (fire_reports.hpp)
    double ignitionTime;
    bool willIgnite;
    bool ignited;
    double burnoutTime;   //simulation time (s) at which a burning cell runs out of fuel (burnout.hpp); inf until it ignites
    bool burnedOut;       //burnt out: still counts as burned (ignited stays true) but no longer spreads
    double sigma;
    int spreadDir;
    double rateOfSpread;
    double moistureOneHour;
    double moistureTenHour;
    double moistureHundredHour;
    double moistureLiveHerbaceous;
    double moistureLiveWoody;
    double lastMoistureUpdate;   //simulation time (s) at which moistureOneHour was last brought up to date (drying.hpp)
    //one entry per burning neighbour (key = neighbour cell id, e.g. "500000_5000600"), at most 8
    std::unordered_map<std::string, FireProgress> progress;

    //set the initial conditions for state variables
    State()
        : fuelModelNumber(0)        //fuelModelNumber
        , windDirection(0.0)        //direction wind is coming from
        , windSpeed(0.0)            //wind speed
        , elevation(0.0)            //elevation of the cell
        , x(0)                      //x value of the cell (grid coordinate in m from defined point on map)
        , y(0)                      //y value of the cell (grid coordinate in m from defined point on map)
        , startTime(INFINITY)       //time that a fire starts here by itself
        , reportDelay(0.0)          //s until a fire that starts here is reported
        , ignitionTime(INFINITY)    //time that the cell is going to ignite
        , willIgnite(false)         //whether the fire will ignite                 
        , ignited(false)            //whether the cell has ignited yet
        , burnoutTime(INFINITY)     //time that a burning cell burns out
        , burnedOut(false)          //whether the cell has burnt out
        , sigma(0.0)                //time advance
        , spreadDir(0)              //direction that the fire is coming from
        , rateOfSpread(0.0)       //rate of spread of fire from that direction
        , moistureOneHour(13.6)         //dead fuel < 6 mm thick (twigs, litter), % moisture; set from the weather when the map loads (hybrid_coupled.hpp)
        , moistureTenHour(14.6)         //dead fuel 6-25 mm thick (small branches), % moisture; 1-hour + 1, set when the map loads
        , moistureHundredHour(15.6)     //dead fuel 25-75 mm thick (larger branches), % moisture; 1-hour + 2, set when the map loads
        , moistureLiveHerbaceous(30.0)  //living grasses and plants, % moisture
        , moistureLiveWoody(30.0)       //living shrubs and leaves, % moisture
        , lastMoistureUpdate(0.0) {}
};

//Check whether the cell has changed. Moisture is included so that a soaked cell (spread rate 0, nothing else changes
//while it dries) still counts as changed and its next re-check gets scheduled (cell.hpp).
inline bool operator!=(const State& x, const State& y)
{
    return x.ignited != y.ignited || x.willIgnite != y.willIgnite || x.ignitionTime != y.ignitionTime || x.sigma != y.sigma
        || x.moistureOneHour != y.moistureOneHour || x.burnoutTime != y.burnoutTime || x.burnedOut != y.burnedOut;
}

//Set the information for the logging stream
inline std::ostream& operator<<(std::ostream& os, const State& x)
{
    return os << x.x << ":" << x.y << ":" << x.ignited << ":" << x.willIgnite << ":" << x.ignitionTime  << ":" << x.sigma << ":" << x.spreadDir << ":" << x.rateOfSpread;
}

//pull the data from the JSON file
inline void from_json(const nlohmann::json& j, State& s)
{
    s.ignited = j.at("ignited");
    //A cell that starts ignited has been burning since t = 0; neighbours count their wait from it (cell.hpp).
    s.ignitionTime = s.ignited ? 0.0 : std::numeric_limits<double>::infinity();
    //Optional: a fire that starts here later than t = 0. Any number of cells can have one.
    s.startTime = j.value("startTime", std::numeric_limits<double>::infinity());
    s.reportDelay = j.value("reportDelay", 0.0);
    s.x = j.at("x");
    s.y = j.at("y");
    s.elevation = j.at("elevation");
    s.fuelModelNumber = j.at("fuelModelNumber");
    s.windDirection = j.at("windDirection");
    s.windSpeed = j.at("windSpeed");
}