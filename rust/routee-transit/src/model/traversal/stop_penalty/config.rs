use routee_compass_core::model::unit::{EnergyRateUnit, EnergyUnit};
use serde::{Deserialize, Serialize};
use uom::si::f64::{Energy, Mass, Ratio};

/// Supported transit vehicle powertrain types for stop penalty modeling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitVehicleType {
    Bev,
    Ice,
}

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
/// vehicle type, mass estimate, energy units, battery capacity (for BEVs),
/// and whether trip energy accumulation is enabled.
#[derive(Deserialize)]
pub struct VehicleStopConfig {
    pub name: String,
    #[serde(rename = "type")]
    pub vehicle_type: TransitVehicleType,
    pub mass_estimate_lbs: f64,
    pub energy_rate_unit: EnergyRateUnit,
    pub battery_capacity: Option<f64>,
    pub battery_capacity_unit: Option<EnergyUnit>,
    pub include_trip_energy: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use routee_compass_core::model::unit::{EnergyRateUnit, EnergyUnit};
    use serde_json::json;

    #[test]
    fn test_deserialize_transit_vehicle_type() {
        let bev: TransitVehicleType = serde_json::from_value(json!("bev")).unwrap();
        let ice: TransitVehicleType = serde_json::from_value(json!("ice")).unwrap();
        assert_eq!(bev, TransitVehicleType::Bev);
        assert_eq!(ice, TransitVehicleType::Ice);
        assert!(serde_json::from_value::<TransitVehicleType>(json!("unknown")).is_err());
    }

    #[test]
    fn test_deserialize_vehicle_stop_config_bev_and_ice() {
        let bev_json = json!({
            "name": "Transit_Bus_Battery_Electric",
            "type": "bev",
            "mass_estimate_lbs": 40000.0,
            "energy_rate_unit": "kWh/mile",
            "battery_capacity": 500.0,
            "battery_capacity_unit": "kilowatt_hours"
        });
        let bev_cfg: VehicleStopConfig = serde_json::from_value(bev_json).unwrap();
        assert_eq!(bev_cfg.vehicle_type, TransitVehicleType::Bev);
        assert_eq!(bev_cfg.energy_rate_unit, EnergyRateUnit::KWHPM);
        assert_eq!(
            bev_cfg.battery_capacity_unit,
            Some(EnergyUnit::KilowattHours)
        );

        let ice_json = json!({
            "name": "Transit_Bus_Diesel",
            "type": "ice",
            "mass_estimate_lbs": 30000.0,
            "energy_rate_unit": "gallons diesel/mile"
        });
        let ice_cfg: VehicleStopConfig = serde_json::from_value(ice_json).unwrap();
        assert_eq!(ice_cfg.vehicle_type, TransitVehicleType::Ice);
        assert_eq!(ice_cfg.energy_rate_unit, EnergyRateUnit::GDPM);
        assert!(ice_cfg.battery_capacity.is_none());
    }
}
