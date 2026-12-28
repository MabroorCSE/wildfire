#include <limits>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "rl_environment.hpp"

namespace py = pybind11;

PYBIND11_MODULE(wildfire_env, m)
{
    m.doc() = "Python bindings for the hybrid DEVS/Cell-DEVS wildfire simulation, for RL training.";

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
        .def("close", &WildfireEnvironment::close);
}
