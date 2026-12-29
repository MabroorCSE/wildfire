#include <limits>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "rl_environment.hpp"

namespace py = pybind11;

PYBIND11_MODULE(wildfire_env, m)
{
    m.doc() = "Python bindings for the hybrid DEVS/Cell-DEVS wildfire simulation, for RL training.";

    m.attr("AFTER_END") = afterEnd;   // s, see cell_facts.hpp

    py::class_<Weather>(m, "Weather")
        .def(py::init([](double temperature, double relativeHumidity, std::optional<double> windSpeed10m, std::optional<double> windDirection) {
            return Weather{temperature, relativeHumidity, windSpeed10m, windDirection};
        }), py::arg("temperature") = Weather().temperature, py::arg("relative_humidity") = Weather().relativeHumidity,
            py::arg("wind_speed_10m") = py::none(), py::arg("wind_direction") = py::none());

    py::class_<AheadCell>(m, "AheadCell")
        .def_readonly("cell_id", &AheadCell::cellId)
        .def_readonly("steps", &AheadCell::steps)
        .def_readonly("arrival_time", &AheadCell::arrivalTime)
        .def_readonly("aircraft_first", &AheadCell::aircraftFirst);

    py::class_<CellFacts>(m, "CellFacts")
        .def_readonly("cell_id", &CellFacts::cellId)
        .def_readonly("steps", &CellFacts::steps)
        .def_readonly("time_to_fire", &CellFacts::timeToFire)
        .def_readonly("cells_behind", &CellFacts::cellsBehind)
        .def_readonly("moisture", &CellFacts::moisture)
        .def_readonly("time_until_can_burn", &CellFacts::timeUntilCanBurn)
        .def_property_readonly("burning_neighbours", [](const CellFacts& c) { return c.neighbours.burning; })
        .def_property_readonly("burnable_neighbours", [](const CellFacts& c) { return c.neighbours.canBurn; })
        .def_property_readonly("soaked_neighbours", [](const CellFacts& c) { return c.neighbours.soaked; })
        .def_readonly("steps_to_edge", &CellFacts::stepsToEdge)
        .def_property_readonly("downwind_from_fire", [](const CellFacts& c) { return c.fromFire.downwind; })
        .def_property_readonly("sideways_from_fire", [](const CellFacts& c) { return c.fromFire.sideways; })
        .def_property_readonly("downwind_from_last_drop", [](const CellFacts& c) { return c.fromLastDrop.downwind; })
        .def_property_readonly("sideways_from_last_drop", [](const CellFacts& c) { return c.fromLastDrop.sideways; })
        .def_readonly("is_last_target", &CellFacts::isLastTarget)
        .def_readonly("drops_before_fire", &CellFacts::dropsBeforeFire);

    py::class_<FireFacts>(m, "FireFacts")
        .def_readonly("cells_burned", &FireFacts::cellsBurned)
        .def_readonly("cells_burning", &FireFacts::cellsBurning)
        .def_readonly("ignited_last_hour", &FireFacts::ignitedLastHour)
        .def_readonly("cells_forecast", &FireFacts::cellsForecast)
        .def_readonly("time_to_edge", &FireFacts::timeToEdge)
        .def_readonly("time_left", &FireFacts::timeLeft)
        .def_readonly("wind_speed", &FireFacts::windSpeed)
        .def_readonly("temperature", &FireFacts::temperature)
        .def_readonly("humidity", &FireFacts::humidity)
        .def_readonly("still_spreading", &FireFacts::stillSpreading)
        .def_readonly("has_dropped", &FireFacts::hasDropped);

    py::class_<DecisionFacts>(m, "DecisionFacts")
        .def_readonly("fire", &DecisionFacts::fire)
        .def_readonly("cells", &DecisionFacts::cells);

    py::class_<WildfireEnvironment>(m, "WildfireEnvironment")
        .def(py::init<std::string, double, int, std::optional<std::pair<double, double>>, Weather, double>(), py::arg("config_path"), py::arg("horizon") = 72000.0, py::arg("cells_per_decision") = 5, py::arg("base") = py::none(), py::arg("weather") = Weather(), py::arg("first_order_delay") = 0.0)
        .def("reset", &WildfireEnvironment::reset)
        .def("step", &WildfireEnvironment::step, py::arg("target_cell_ids") = std::vector<std::string>{})
        .def("time", &WildfireEnvironment::time)
        .def("ignited_cells", &WildfireEnvironment::ignitedCells)
        .def("can_still_burn", &WildfireEnvironment::canStillBurn, py::arg("cell_id"))
        .def("outcome", &WildfireEnvironment::outcome)
        .def("top_dangerous_cells", &WildfireEnvironment::topDangerousCells)
        .def("front_forecast", &WildfireEnvironment::frontForecast)
        .def("front_targets", py::overload_cast<>(&WildfireEnvironment::frontTargets, py::const_))
        .def("forecast_ahead", &WildfireEnvironment::forecastAhead, py::arg("max_steps"), py::arg("until") = std::numeric_limits<double>::infinity())
        .def("facts", &WildfireEnvironment::facts, py::arg("max_steps") = 4)
        .def("close", &WildfireEnvironment::close);
}
