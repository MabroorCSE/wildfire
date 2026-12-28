#pragma once

#include <iostream>
#include <limits>
#include <string>
#include <cadmium/core/modeling/atomic.hpp>
#include <cadmium/celldevs/core/msg.hpp>
#include "cell_command.hpp"
#include "map_layout.hpp"
#include "state.hpp"
#include <cmath>
#include <algorithm>

enum class AircraftPhase
{
    Idle,
    FlyingToTarget,
    Dropping,
    Returning,
    Refilling
};

struct AircraftState
{
    double x;
    double y;
    double targetX;
    double targetY;
    double waterLeft;
    AircraftPhase phase;
    double sigma;
    std::string targetCellId;

    explicit AircraftState(double baseX, double baseY, double tankSize)
        : x(baseX), y(baseY), targetX(baseX), targetY(baseY), waterLeft(tankSize), phase(AircraftPhase::Idle), sigma(std::numeric_limits<double>::infinity()), targetCellId(""){}
};

inline std::ostream& operator<<(std::ostream& os, const AircraftState& s)
{
    return os << s.x << "," << s.y << "," << s.targetX << "," << s.targetY << "," << s.waterLeft << "," << static_cast<int>(s.phase) << "," << s.sigma;
}

class Aircraft : public cadmium::Atomic<AircraftState>
{
    public:
        cadmium::Port<CellCommand> cellCommandOut;
        cadmium::Port<CellCommand> orderIn;
        cadmium::Port<std::string> readyOut;

        double baseX;
        double baseY;
        double tankSize;
        double dropAmount;
        double flowRate;
        double refillTime;
        double speed;

        explicit Aircraft(const std::string& id, double baseX, double baseY, double tankSize, double flowRate, double refillTime, double speed = 50.0)
            : cadmium::Atomic<AircraftState>(id, AircraftState(baseX, baseY, tankSize)),
            baseX(baseX), baseY(baseY), tankSize(tankSize), dropAmount(tankSize), flowRate(flowRate), refillTime(refillTime), speed(speed)
        {
            orderIn = addInPort<CellCommand>("orderIn");
            readyOut = addOutPort<std::string>("readyOut");
            cellCommandOut = addOutPort<CellCommand>("cellCommandOut");
        }

        void internalTransition(AircraftState& s) const override
        {
            switch (s.phase)
            {
                case AircraftPhase::FlyingToTarget:
                    s.x = s.targetX;
                    s.y = s.targetY;
                    s.phase = AircraftPhase::Dropping;
                    s.sigma = dropVolume(s)/flowRate;
                    break;

                case AircraftPhase::Dropping:
                    s.waterLeft -= dropVolume(s); // later (partial drops): if waterLeft > 0, don't go to Returning.
                    s.phase = AircraftPhase::Returning;
                    s.sigma = std::hypot(baseX - s.x, baseY - s.y) / speed;
                    break;

                case AircraftPhase::Returning:
                    s.x = baseX;
                    s.y = baseY;
                    s.phase = AircraftPhase::Refilling;
                    s.sigma = refillTime;
                    break;

                case AircraftPhase::Refilling:
                    s.waterLeft = tankSize;
                    s.phase = AircraftPhase::Idle;
                    s.sigma = std::numeric_limits<double>::infinity();
                    break;

                default:  // Idle: never has an internal event
                    break;
            }
        }

        void externalTransition(AircraftState& s, double e) const override
        {
            s.sigma -= e;
            if (s.phase != AircraftPhase::Idle){
                return;
            }

            s.targetCellId = orderIn->getBag().front().targetCellId;
            auto [tx, ty] = parseCellId(s.targetCellId);
            s.targetX = tx;
            s.targetY = ty;
            s.phase = AircraftPhase::FlyingToTarget;
            s.sigma = std::hypot(s.targetX - s.x, s.targetY - s.y) / speed;
        }


        void output(const AircraftState& s) const override
        {
            switch (s.phase)
            {
                case AircraftPhase::FlyingToTarget:
                    cellCommandOut->addMessage(CellCommand{s.targetCellId, dropVolume(s)});
                    break;

                case AircraftPhase::Refilling:
                    readyOut->addMessage(getId());
                    break;

                default:  // other phases end without sending anything
                    break;
            }
        }

        //Where the aircraft is now (base while idle); used to forecast its arrival time at a target.
        [[nodiscard]] std::pair<double, double> position() const { return {state.x, state.y}; }

        //Cell id of the last order, empty if there has been none.
        [[nodiscard]] const std::string& lastTarget() const { return state.targetCellId; }

        //Seconds to fly from where the aircraft is now to a target at (x, y). The water lands at the end of this flight.
        [[nodiscard]] double flightTimeTo(double x, double y) const
        {
            return std::hypot(x - state.x, y - state.y) / speed;
        }

        //Seconds for a full trip from base to a target at (x, y): fly out, drop a full load, fly back, refill.
        //Same rules as the transitions above, so it matches when readyOut is sent after an order from base.
        [[nodiscard]] double roundTripTime(double x, double y) const
        {
            const double flight = std::hypot(x - baseX, y - baseY) / speed;
            const double drop = std::min(dropAmount, tankSize) / flowRate;
            return flight + drop + flight + refillTime;
        }

        double dropVolume(const AircraftState& s) const{
            return std::min(dropAmount, s.waterLeft);
        }

        [[nodiscard]] double timeAdvance(const AircraftState& s) const override
        {
            return s.sigma;
        }
};

