use super::config::{VehicleStopConfig, VehicleStopMetadata};
use super::gtfs_stops::load_stop_edge_mapping;
use super::service::TransitStopPenaltyService;
use routee_compass_core::{
    config::{ops::strip_type_from_config, ConfigJsonExtensions},
    model::traversal::{TraversalModelBuilder, TraversalModelError, TraversalModelService},
};
use routee_compass_powertrain::model::energy_model_ops;
use std::{collections::HashMap, path::Path, sync::Arc};
use uom::si::f64::Mass;

/// Builder that reads vehicle config files (for mass estimates) and the GTFS
/// stop-edge mapping file to construct a [`TransitStopPenaltyService`].
pub struct TransitStopPenaltyBuilder {}

impl TraversalModelBuilder for TransitStopPenaltyBuilder {
    fn build(
        &self,
        parameters: &serde_json::Value,
    ) -> Result<Arc<dyn TraversalModelService>, TraversalModelError> {
        let parent_key = String::from("transit stop penalty traversal model");

        let vehicle_files = parameters
            .get_config_array(&"vehicle_input_files", &parent_key)
            .map_err(|e| TraversalModelError::BuildError(e.to_string()))?;

        let stop_edge_mapping_file = parameters
            .get("stop_edge_mapping_input_file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                TraversalModelError::BuildError(String::from(
                    "missing key 'stop_edge_mapping_input_file'",
                ))
            })?;
        let stop_edge_mapping =
            load_stop_edge_mapping(&std::path::PathBuf::from(stop_edge_mapping_file))?;

        let top_level_include_trip_energy: Option<bool> = parameters
            .get("include_trip_energy")
            .and_then(|v| v.as_bool());

        let mut vehicle_library: HashMap<String, VehicleStopMetadata> = HashMap::new();
        for vehicle_file in vehicle_files {
            let file_path = vehicle_file.as_str().ok_or_else(|| {
                TraversalModelError::BuildError("vehicle file path must be a string".to_string())
            })?;

            let vehicle_config = config::Config::builder()
                .add_source(config::File::with_name(file_path))
                .build()
                .map_err(|e| {
                    TraversalModelError::BuildError(format!(
                        "failed to read vehicle config file '{}': {}",
                        file_path, e
                    ))
                })?;

            let mut vehicle_json = vehicle_config
                .try_deserialize::<serde_json::Value>()
                .map_err(|e| {
                    TraversalModelError::BuildError(format!(
                        "failed to parse vehicle config file '{}': {}",
                        file_path, e
                    ))
                })?
                .normalize_file_paths(Path::new(file_path), None)
                .map_err(|e| {
                    TraversalModelError::BuildError(format!(
                        "failed to normalize file paths in vehicle config file '{}': {}",
                        file_path, e
                    ))
                })?;

            if let Some(include_trip_energy) = top_level_include_trip_energy {
                vehicle_json["include_trip_energy"] = serde_json::Value::Bool(include_trip_energy);
            }

            let (vehicle_json, vehicle_type) =
                strip_type_from_config(&vehicle_json).map_err(|e| {
                    TraversalModelError::BuildError(format!(
                        "vehicle model missing 'type' field in '{}': {}",
                        file_path, e
                    ))
                })?;

            let config: VehicleStopConfig = serde_json::from_value(vehicle_json).map_err(|e| {
                TraversalModelError::BuildError(format!(
                    "failure reading vehicle configuration for '{}': {e}",
                    file_path
                ))
            })?;

            let mass_estimate = Mass::new::<uom::si::mass::pound>(config.mass_estimate_lbs);
            let energy_unit = config.energy_rate_unit.associated_energy_unit();
            let include_trip_energy = config.include_trip_energy.unwrap_or(true);

            let metadata = match vehicle_type.as_str() {
                "bev" => {
                    let cap_val = config.battery_capacity.ok_or_else(|| {
                        TraversalModelError::BuildError(format!(
                            "missing 'battery_capacity' in BEV config '{}'",
                            file_path
                        ))
                    })?;
                    let cap_unit = config.battery_capacity_unit.ok_or_else(|| {
                        TraversalModelError::BuildError(format!(
                            "missing 'battery_capacity_unit' in BEV config '{}'",
                            file_path
                        ))
                    })?;
                    let battery_capacity = cap_unit.to_uom(cap_val);
                    let starting_soc =
                        energy_model_ops::soc_from_energy(battery_capacity, battery_capacity)
                            .map_err(|e| {
                                TraversalModelError::BuildError(format!(
                                    "Error building Transit Stop Penalty model due to {e}"
                                ))
                            })?;
                    VehicleStopMetadata::Bev {
                        mass_estimate,
                        energy_unit,
                        battery_capacity,
                        starting_soc,
                        include_trip_energy,
                    }
                }
                "ice" => VehicleStopMetadata::Ice {
                    mass_estimate,
                    energy_unit,
                    include_trip_energy,
                },
                _ => {
                    return Err(TraversalModelError::BuildError(format!(
                        "unknown vehicle model type in '{}': {}",
                        file_path, vehicle_type
                    )));
                }
            };

            vehicle_library.insert(config.name, metadata);
        }

        let service = TransitStopPenaltyService::new(vehicle_library, stop_edge_mapping);
        Ok(Arc::new(service))
    }
}
