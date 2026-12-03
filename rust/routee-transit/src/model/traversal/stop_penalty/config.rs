use routee_compass_core::model::unit::{EnergyRateUnit, EnergyUnit};
use serde::Deserialize;
use uom::si::f64::{Energy, Mass, Ratio};

/// Vehicle metadata needed by the stop penalty traversal model.
#[derive(Clone, Debug)]
pub enum VehicleStopMetadata {
    Bev {
        mass_estimate: Mass,
        energy_unit: EnergyUnit,
        battery_capacity: Energy,
        starting_soc: Ratio,
        include_trip_energy: bool,
    },
    Ice {
        mass_estimate: Mass,
        energy_unit: EnergyUnit,
        include_trip_energy: bool,
    },
}

/// Minimal config extracted from each vehicle JSON file to obtain its name,
/// mass estimate, energy units, battery capacity (for BEVs), and whether trip
/// energy accumulation is enabled.
#[derive(Deserialize)]
pub struct VehicleStopConfig {
    pub name: String,
    pub mass_estimate_lbs: f64,
    pub energy_rate_unit: EnergyRateUnit,
    pub battery_capacity: Option<f64>,
    pub battery_capacity_unit: Option<EnergyUnit>,
    pub include_trip_energy: Option<bool>,
}
