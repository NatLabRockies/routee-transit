use routee_compass_core::model::unit::{EnergyRateUnit, EnergyUnit};
use serde::{Deserialize, Serialize};

/// Supported transit vehicle powertrain types for stop penalty modeling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitVehicleType {
    Bev,
    Ice,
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
    use serde_json::json;

    #[test]
    fn test_deserialize_transit_vehicle_type() {
        let bev: TransitVehicleType = serde_json::from_value(json!("bev")).unwrap();
        let ice: TransitVehicleType = serde_json::from_value(json!("ice")).unwrap();
        assert_eq!(bev, TransitVehicleType::Bev);
        assert_eq!(ice, TransitVehicleType::Ice);
        assert!(serde_json::from_value::<TransitVehicleType>(json!("unknown")).is_err());
    }
}
