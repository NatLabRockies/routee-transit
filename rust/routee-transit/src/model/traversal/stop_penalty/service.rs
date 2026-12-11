use crate::model::traversal::stop_penalty::VehicleStopMetadata;

use super::gtfs_stops::StopEdgeMapping;
use super::model::TransitStopPenaltyModel;
use routee_compass_core::model::traversal::{
    TraversalModel, TraversalModelError, TraversalModelService,
};
use routee_compass_powertrain::model::energy_model_ops;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// Service that holds stop-edge mappings and vehicle metadata, building a
/// per-query [`TransitStopPenaltyModel`] based on `model_name` and `trip_id`.
#[derive(Clone)]
pub struct TransitStopPenaltyService {
    pub vehicle_library: HashMap<String, VehicleStopMetadata>,
    pub stop_edge_mapping: StopEdgeMapping,
}

impl TransitStopPenaltyService {
    pub fn new(
        vehicle_library: HashMap<String, VehicleStopMetadata>,
        stop_edge_mapping: StopEdgeMapping,
    ) -> Self {
        Self {
            vehicle_library,
            stop_edge_mapping,
        }
    }
}

impl TraversalModelService for TransitStopPenaltyService {
    fn build(
        &self,
        query: &serde_json::Value,
    ) -> Result<Arc<dyn TraversalModel>, TraversalModelError> {
        let model_name = query
            .get("model_name")
            .ok_or_else(|| {
                TraversalModelError::BuildError("query missing 'model_name' field".to_string())
            })?
            .as_str()
            .ok_or_else(|| {
                TraversalModelError::BuildError("query 'model_name' is not a string".to_string())
            })?;

        let mut vehicle = self
            .vehicle_library
            .get(model_name)
            .cloned()
            .ok_or_else(|| {
                TraversalModelError::BuildError(format!(
                    "unknown vehicle model '{}', must be one of [{}]",
                    model_name,
                    self.vehicle_library
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;

        if let VehicleStopMetadata::Bev {
            battery_capacity,
            starting_soc,
            ..
        } = &mut vehicle
        {
            if let Some(starting_energy) =
                energy_model_ops::get_query_start_energy(query, *battery_capacity)?
            {
                *starting_soc =
                    energy_model_ops::soc_from_energy(starting_energy, *battery_capacity).map_err(
                        |e| {
                            TraversalModelError::BuildError(format!(
                                "Error building Transit Stop Penalty model due to {e}"
                            ))
                        },
                    )?;
            }
        }

        let trip_id = query
            .get("trip_id")
            .and_then(|v| v.as_str())
            .map(String::from);

        let include_stop_penalty = query
            .get("include_stop_penalty")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let stop_edges = match &trip_id {
            Some(tid) => self.stop_edge_mapping.get(tid).cloned().unwrap_or_default(),
            None => HashSet::new(),
        };

        if let Some(tid) = &trip_id {
            log::debug!(
                "transit stop penalty query for trip_id='{}': {} stop edges, include_stop_penalty={}",
                tid,
                stop_edges.len(),
                include_stop_penalty
            );
        }

        let model = TransitStopPenaltyModel::new(vehicle, stop_edges, include_stop_penalty);
        Ok(Arc::new(model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use routee_compass_core::model::{network::EdgeId, unit::EnergyUnit};
    use serde_json::json;
    use uom::si::f64::{Energy, Mass, Ratio};

    fn mock_service() -> TransitStopPenaltyService {
        let mut vehicle_library = HashMap::new();
        vehicle_library.insert(
            "test_bev".to_string(),
            VehicleStopMetadata::Bev {
                mass_estimate: Mass::new::<uom::si::mass::pound>(40_000.0),
                energy_unit: EnergyUnit::KilowattHours,
                battery_capacity: Energy::new::<uom::si::energy::kilowatt_hour>(500.0),
                starting_soc: Ratio::new::<uom::si::ratio::percent>(100.0),
                include_trip_energy: true,
            },
        );
        let mut stop_edge_mapping = StopEdgeMapping::new();
        stop_edge_mapping.insert("T1".to_string(), HashSet::from([EdgeId(10), EdgeId(20)]));
        TransitStopPenaltyService::new(vehicle_library, stop_edge_mapping)
    }

    #[test]
    fn test_service_builds_model_for_known_vehicle() {
        let service = mock_service();
        let query = json!({
            "model_name": "test_bev",
            "trip_id": "T1",
            "starting_soc_percent": 80.0
        });
        let model = service.build(&query).expect("service build should succeed");
        assert_eq!(model.name(), "Transit Stop Penalty Traversal Model");
    }

    #[test]
    fn test_service_rejects_missing_or_unknown_model_name() {
        let service = mock_service();
        assert!(service.build(&json!({})).is_err());
        assert!(service.build(&json!({ "model_name": "unknown" })).is_err());
    }
}
