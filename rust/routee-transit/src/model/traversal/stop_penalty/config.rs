use routee_compass_core::model::{
    traversal::TraversalModelError,
    unit::{EnergyRateUnit, EnergyUnit},
};
use routee_compass_powertrain::model::energy_model_ops;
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

impl VehicleStopMetadata {
    pub fn new(config: &VehicleStopConfig) -> Result<Self, TraversalModelError> {
        let mass_estimate = Mass::new::<uom::si::mass::pound>(config.mass_estimate_lbs);
        let energy_unit = config.energy_rate_unit.associated_energy_unit();
        let include_trip_energy = config.include_trip_energy.unwrap_or(true);

        match config.vehicle_type {
            TransitVehicleType::Bev => {
                let cap_val = config.battery_capacity.ok_or_else(|| {
                    TraversalModelError::BuildError(format!(
                        "missing 'battery_capacity' in BEV config '{}'",
                        config.name
                    ))
                })?;
                let cap_unit = config.battery_capacity_unit.ok_or_else(|| {
                    TraversalModelError::BuildError(format!(
                        "missing 'battery_capacity_unit' in BEV config '{}'",
                        config.name
                    ))
                })?;
                let battery_capacity = cap_unit.to_uom(cap_val);
                let starting_soc =
                    energy_model_ops::soc_from_energy(battery_capacity, battery_capacity).map_err(
                        |e| {
                            TraversalModelError::BuildError(format!(
                                "Error building Transit Stop Penalty model due to {e}"
                            ))
                        },
                    )?;
                Ok(VehicleStopMetadata::Bev {
                    mass_estimate,
                    energy_unit,
                    battery_capacity,
                    starting_soc,
                    include_trip_energy,
                })
            }
            TransitVehicleType::Ice => Ok(VehicleStopMetadata::Ice {
                mass_estimate,
                energy_unit,
                include_trip_energy,
            }),
        }
    }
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

        assert!(matches!(
            VehicleStopMetadata::new(&bev_cfg).unwrap(),
            VehicleStopMetadata::Bev { .. }
        ));
        assert!(matches!(
            VehicleStopMetadata::new(&ice_cfg).unwrap(),
            VehicleStopMetadata::Ice { .. }
        ));
    }
}
