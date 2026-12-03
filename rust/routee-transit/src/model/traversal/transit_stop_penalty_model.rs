use super::gtfs_stops::{load_stop_edge_mapping, StopEdgeMapping};
use routee_compass_core::{
    algorithm::search::SearchTree,
    config::{ops::strip_type_from_config, ConfigJsonExtensions},
    model::{
        network::{Edge, EdgeId, Vertex},
        state::{InputFeature, StateModel, StateVariable, StateVariableConfig},
        traversal::{
            EdgeFrontierContext, TraversalModel, TraversalModelBuilder, TraversalModelError,
            TraversalModelService,
        },
        unit::{EnergyRateUnit, EnergyUnit, RatioUnit},
    },
};
use routee_compass_powertrain::model::{energy_model_ops, fieldname};
use serde::Deserialize;
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};
use uom::{
    si::f64::{Energy, Mass, Ratio},
    ConstZero,
};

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
struct VehicleStopConfig {
    name: String,
    mass_estimate_lbs: f64,
    energy_rate_unit: EnergyRateUnit,
    battery_capacity: Option<f64>,
    battery_capacity_unit: Option<EnergyUnit>,
    include_trip_energy: Option<bool>,
}

/// Standalone traversal model that applies a GTFS kinetic energy stop penalty
/// (`KE = 0.5 * mass * v^2`) on edges containing stops for a transit trip.
///
/// Designed to run after the upstream `routee-compass-powertrain` `energy`
/// traversal model in a `combined` traversal model setup.
#[derive(Clone)]
pub struct TransitStopPenaltyModel {
    vehicle: VehicleStopMetadata,
    /// The set of edge_ids that have stops for this specific trip
    stop_edges: HashSet<EdgeId>,
    /// Whether to include the stop energy penalty during traversal
    include_stop_penalty: bool,
}

impl TransitStopPenaltyModel {
    pub fn new(
        vehicle: VehicleStopMetadata,
        stop_edges: HashSet<EdgeId>,
        include_stop_penalty: bool,
    ) -> Self {
        Self {
            vehicle,
            stop_edges,
            include_stop_penalty,
        }
    }

    /// Compute the stop energy penalty for a given edge.
    ///
    /// Uses kinetic energy formula: KE = 0.5 * mass * v²
    /// This represents the energy needed to accelerate from 0 to the average
    /// link speed after stopping at a transit stop.
    pub fn compute_stop_penalty(
        &self,
        edge: &Edge,
        state: &[StateVariable],
        state_model: &StateModel,
    ) -> Result<Energy, TraversalModelError> {
        if !self.include_stop_penalty || !self.stop_edges.contains(&edge.edge_id) {
            return Ok(Energy::ZERO);
        }

        let speed = state_model.get_speed(state, fieldname::EDGE_SPEED)?;
        let mass = match &self.vehicle {
            VehicleStopMetadata::Bev { mass_estimate, .. } => *mass_estimate,
            VehicleStopMetadata::Ice { mass_estimate, .. } => *mass_estimate,
        };

        let ke = 0.5 * mass * speed * speed;
        Ok(ke)
    }
}

impl TraversalModel for TransitStopPenaltyModel {
    fn name(&self) -> String {
        "Transit Stop Penalty Traversal Model".to_string()
    }

    fn input_features(&self) -> Vec<InputFeature> {
        match &self.vehicle {
            VehicleStopMetadata::Bev {
                include_trip_energy,
                ..
            } => {
                let mut features = vec![
                    InputFeature::Speed {
                        name: String::from(fieldname::EDGE_SPEED),
                        unit: None,
                    },
                    InputFeature::Energy {
                        name: String::from(fieldname::EDGE_ENERGY_ELECTRIC),
                        unit: None,
                    },
                    InputFeature::Ratio {
                        name: String::from(fieldname::TRIP_SOC),
                        unit: None,
                    },
                    InputFeature::Energy {
                        name: String::from(fieldname::BATTERY_CAPACITY),
                        unit: None,
                    },
                ];
                if *include_trip_energy {
                    features.push(InputFeature::Energy {
                        name: String::from(fieldname::TRIP_ENERGY_ELECTRIC),
                        unit: None,
                    });
                }
                features
            }
            VehicleStopMetadata::Ice {
                include_trip_energy,
                ..
            } => {
                let mut features = vec![
                    InputFeature::Speed {
                        name: String::from(fieldname::EDGE_SPEED),
                        unit: None,
                    },
                    InputFeature::Energy {
                        name: String::from(fieldname::EDGE_ENERGY_LIQUID),
                        unit: None,
                    },
                ];
                if *include_trip_energy {
                    features.push(InputFeature::Energy {
                        name: String::from(fieldname::TRIP_ENERGY_LIQUID),
                        unit: None,
                    });
                }
                features
            }
        }
    }

    fn output_features(&self) -> Vec<(String, StateVariableConfig)> {
        match &self.vehicle {
            VehicleStopMetadata::Bev {
                energy_unit,
                starting_soc,
                include_trip_energy,
                ..
            } => {
                let mut features = vec![
                    (
                        String::from(fieldname::EDGE_ENERGY_ELECTRIC),
                        StateVariableConfig::Energy {
                            initial: Energy::ZERO,
                            accumulator: false,
                            output_unit: Some(*energy_unit),
                        },
                    ),
                    (
                        String::from(fieldname::TRIP_SOC),
                        StateVariableConfig::Ratio {
                            initial: *starting_soc,
                            accumulator: true,
                            output_unit: Some(RatioUnit::default()),
                        },
                    ),
                ];
                if *include_trip_energy {
                    features.push((
                        String::from(fieldname::TRIP_ENERGY_ELECTRIC),
                        StateVariableConfig::Energy {
                            initial: Energy::ZERO,
                            accumulator: true,
                            output_unit: Some(*energy_unit),
                        },
                    ));
                }
                features
            }
            VehicleStopMetadata::Ice {
                energy_unit,
                include_trip_energy,
                ..
            } => {
                let mut features = vec![(
                    String::from(fieldname::EDGE_ENERGY_LIQUID),
                    StateVariableConfig::Energy {
                        initial: Energy::ZERO,
                        accumulator: false,
                        output_unit: Some(*energy_unit),
                    },
                )];
                if *include_trip_energy {
                    features.push((
                        String::from(fieldname::TRIP_ENERGY_LIQUID),
                        StateVariableConfig::Energy {
                            initial: Energy::ZERO,
                            accumulator: true,
                            output_unit: Some(*energy_unit),
                        },
                    ));
                }
                features
            }
        }
    }

    fn traverse_edge(
        &self,
        ctx: &EdgeFrontierContext,
        state: &mut Vec<StateVariable>,
        state_model: &StateModel,
    ) -> Result<(), TraversalModelError> {
        let stop_penalty = self.compute_stop_penalty(ctx.edge, state, state_model)?;
        if stop_penalty == Energy::ZERO {
            return Ok(());
        }

        match &self.vehicle {
            VehicleStopMetadata::Bev {
                include_trip_energy,
                ..
            } => {
                state_model.add_energy(state, fieldname::EDGE_ENERGY_ELECTRIC, &stop_penalty)?;
                if *include_trip_energy {
                    state_model.add_energy(
                        state,
                        fieldname::TRIP_ENERGY_ELECTRIC,
                        &stop_penalty,
                    )?;
                }
                let current_soc = state_model.get_ratio(state, fieldname::TRIP_SOC)?;
                let battery_capacity =
                    state_model.get_energy(state, fieldname::BATTERY_CAPACITY)?;
                let end_soc = energy_model_ops::update_soc_percent(
                    current_soc,
                    stop_penalty,
                    battery_capacity,
                )?;
                state_model.set_ratio(state, fieldname::TRIP_SOC, &end_soc)?;
            }
            VehicleStopMetadata::Ice {
                include_trip_energy,
                ..
            } => {
                state_model.add_energy(state, fieldname::EDGE_ENERGY_LIQUID, &stop_penalty)?;
                if *include_trip_energy {
                    state_model.add_energy(state, fieldname::TRIP_ENERGY_LIQUID, &stop_penalty)?;
                }
            }
        }

        Ok(())
    }

    fn estimate_traversal(
        &self,
        _od: (&Vertex, &Vertex),
        _state: &mut Vec<StateVariable>,
        _tree: &SearchTree,
        _state_model: &StateModel,
    ) -> Result<(), TraversalModelError> {
        // No stop penalty in the heuristic to keep it admissible for A*
        Ok(())
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use routee_compass_core::model::{
        label::Label,
        traversal::default::combined::combined_ops::topological_dependency_sort,
        unit::{EnergyUnit, RatioUnit, SpeedUnit},
    };
    use uom::si::f64::{Length, Velocity};

    fn mock_trajectory(edge_id: usize) -> (Vertex, Edge, Vertex) {
        let src = Vertex::new(0, 0.0, 0.0);
        let edge = Edge::new(
            0,
            edge_id,
            0,
            1,
            Length::new::<uom::si::length::meter>(500.0),
        );
        let dst = Vertex::new(1, 1.0, 1.0);
        (src, edge, dst)
    }

    fn bev_state_model(
        stop_model: &TransitStopPenaltyModel,
        battery_capacity: Energy,
    ) -> StateModel {
        let mut output_features = vec![
            (
                String::from(fieldname::EDGE_SPEED),
                StateVariableConfig::Speed {
                    initial: Velocity::ZERO,
                    accumulator: false,
                    output_unit: Some(SpeedUnit::MPH),
                },
            ),
            (
                String::from(fieldname::EDGE_ENERGY_ELECTRIC),
                StateVariableConfig::Energy {
                    initial: Energy::ZERO,
                    accumulator: false,
                    output_unit: Some(EnergyUnit::KilowattHours),
                },
            ),
            (
                String::from(fieldname::TRIP_ENERGY_ELECTRIC),
                StateVariableConfig::Energy {
                    initial: Energy::ZERO,
                    accumulator: true,
                    output_unit: Some(EnergyUnit::KilowattHours),
                },
            ),
            (
                String::from(fieldname::TRIP_SOC),
                StateVariableConfig::Ratio {
                    initial: Ratio::new::<uom::si::ratio::percent>(100.0),
                    accumulator: true,
                    output_unit: Some(RatioUnit::Percent),
                },
            ),
            (
                String::from(fieldname::BATTERY_CAPACITY),
                StateVariableConfig::Energy {
                    initial: battery_capacity,
                    accumulator: false,
                    output_unit: Some(EnergyUnit::KilowattHours),
                },
            ),
        ];
        output_features.extend(stop_model.output_features());
        StateModel::new(output_features)
    }

    fn ice_state_model(stop_model: &TransitStopPenaltyModel) -> StateModel {
        let mut output_features = vec![
            (
                String::from(fieldname::EDGE_SPEED),
                StateVariableConfig::Speed {
                    initial: Velocity::ZERO,
                    accumulator: false,
                    output_unit: Some(SpeedUnit::MPH),
                },
            ),
            (
                String::from(fieldname::EDGE_ENERGY_LIQUID),
                StateVariableConfig::Energy {
                    initial: Energy::ZERO,
                    accumulator: false,
                    output_unit: Some(EnergyUnit::GallonsDieselEquivalent),
                },
            ),
            (
                String::from(fieldname::TRIP_ENERGY_LIQUID),
                StateVariableConfig::Energy {
                    initial: Energy::ZERO,
                    accumulator: true,
                    output_unit: Some(EnergyUnit::GallonsDieselEquivalent),
                },
            ),
        ];
        output_features.extend(stop_model.output_features());
        StateModel::new(output_features)
    }

    #[test]
    fn test_bev_stop_penalty_adds_kinetic_energy_and_updates_soc() {
        let mass = Mass::new::<uom::si::mass::pound>(40_000.0);
        let battery_capacity = Energy::new::<uom::si::energy::kilowatt_hour>(500.0);
        let stop_edges = HashSet::from([EdgeId(5)]);
        let model = TransitStopPenaltyModel::new(
            VehicleStopMetadata::Bev {
                mass_estimate: mass,
                energy_unit: EnergyUnit::KilowattHours,
                battery_capacity,
                starting_soc: Ratio::new::<uom::si::ratio::percent>(100.0),
                include_trip_energy: true,
            },
            stop_edges,
            true,
        );

        let state_model = bev_state_model(&model, battery_capacity);
        let mut state = state_model.initial_state(None).unwrap();

        let speed = Velocity::new::<uom::si::velocity::meter_per_second>(10.0);
        let base_energy = Energy::new::<uom::si::energy::kilowatt_hour>(2.0);
        let start_soc = energy_model_ops::update_soc_percent(
            Ratio::new::<uom::si::ratio::percent>(100.0),
            base_energy,
            battery_capacity,
        )
        .unwrap();

        state_model
            .set_speed(&mut state, fieldname::EDGE_SPEED, &speed)
            .unwrap();
        state_model
            .set_energy(&mut state, fieldname::EDGE_ENERGY_ELECTRIC, &base_energy)
            .unwrap();
        state_model
            .set_energy(&mut state, fieldname::TRIP_ENERGY_ELECTRIC, &base_energy)
            .unwrap();
        state_model
            .set_ratio(&mut state, fieldname::TRIP_SOC, &start_soc)
            .unwrap();

        let tree = SearchTree::default();
        let (src, edge, dst) = mock_trajectory(5);
        let label = Label::Vertex(src.vertex_id);
        let ctx = EdgeFrontierContext::new(&label, &src, &edge, &dst, &tree);

        model.traverse_edge(&ctx, &mut state, &state_model).unwrap();

        let expected_ke: Energy = 0.5 * mass * speed * speed;
        let expected_total = base_energy + expected_ke;

        let edge_energy = state_model
            .get_energy(&state, fieldname::EDGE_ENERGY_ELECTRIC)
            .unwrap();
        let trip_energy = state_model
            .get_energy(&state, fieldname::TRIP_ENERGY_ELECTRIC)
            .unwrap();
        let final_soc = state_model.get_ratio(&state, fieldname::TRIP_SOC).unwrap();

        let expected_soc = energy_model_ops::update_soc_percent(
            Ratio::new::<uom::si::ratio::percent>(100.0),
            expected_total,
            battery_capacity,
        )
        .unwrap();

        assert!(
            (edge_energy.get::<uom::si::energy::joule>()
                - expected_total.get::<uom::si::energy::joule>())
            .abs()
                < 1e-6
        );
        assert!(
            (trip_energy.get::<uom::si::energy::joule>()
                - expected_total.get::<uom::si::energy::joule>())
            .abs()
                < 1e-6
        );
        assert!(
            (final_soc.get::<uom::si::ratio::percent>()
                - expected_soc.get::<uom::si::ratio::percent>())
            .abs()
                < 1e-9
        );
    }

    #[test]
    fn test_ice_stop_penalty_adds_kinetic_energy() {
        let mass = Mass::new::<uom::si::mass::pound>(30_000.0);
        let stop_edges = HashSet::from([EdgeId(3)]);
        let model = TransitStopPenaltyModel::new(
            VehicleStopMetadata::Ice {
                mass_estimate: mass,
                energy_unit: EnergyUnit::GallonsDieselEquivalent,
                include_trip_energy: true,
            },
            stop_edges,
            true,
        );

        let state_model = ice_state_model(&model);
        let mut state = state_model.initial_state(None).unwrap();

        let speed = Velocity::new::<uom::si::velocity::meter_per_second>(12.0);
        let base_energy = EnergyUnit::GallonsDieselEquivalent.to_uom(0.25);

        state_model
            .set_speed(&mut state, fieldname::EDGE_SPEED, &speed)
            .unwrap();
        state_model
            .set_energy(&mut state, fieldname::EDGE_ENERGY_LIQUID, &base_energy)
            .unwrap();
        state_model
            .set_energy(&mut state, fieldname::TRIP_ENERGY_LIQUID, &base_energy)
            .unwrap();

        let tree = SearchTree::default();
        let (src, edge, dst) = mock_trajectory(3);
        let label = Label::Vertex(src.vertex_id);
        let ctx = EdgeFrontierContext::new(&label, &src, &edge, &dst, &tree);

        model.traverse_edge(&ctx, &mut state, &state_model).unwrap();

        let expected_ke: Energy = 0.5 * mass * speed * speed;
        let expected_total = base_energy + expected_ke;

        let edge_energy = state_model
            .get_energy(&state, fieldname::EDGE_ENERGY_LIQUID)
            .unwrap();
        let trip_energy = state_model
            .get_energy(&state, fieldname::TRIP_ENERGY_LIQUID)
            .unwrap();

        assert!(
            (edge_energy.get::<uom::si::energy::joule>()
                - expected_total.get::<uom::si::energy::joule>())
            .abs()
                < 1e-6
        );
        assert!(
            (trip_energy.get::<uom::si::energy::joule>()
                - expected_total.get::<uom::si::energy::joule>())
            .abs()
                < 1e-6
        );
    }

    #[test]
    fn test_no_penalty_on_non_stop_edge_or_when_disabled() {
        let mass = Mass::new::<uom::si::mass::pound>(40_000.0);
        let battery_capacity = Energy::new::<uom::si::energy::kilowatt_hour>(500.0);
        let stop_edges = HashSet::from([EdgeId(5)]);

        let model = TransitStopPenaltyModel::new(
            VehicleStopMetadata::Bev {
                mass_estimate: mass,
                energy_unit: EnergyUnit::KilowattHours,
                battery_capacity,
                starting_soc: Ratio::new::<uom::si::ratio::percent>(100.0),
                include_trip_energy: true,
            },
            stop_edges.clone(),
            true,
        );

        let state_model = bev_state_model(&model, battery_capacity);
        let mut state = state_model.initial_state(None).unwrap();
        let speed = Velocity::new::<uom::si::velocity::meter_per_second>(10.0);
        let base_energy = Energy::new::<uom::si::energy::kilowatt_hour>(2.0);
        state_model
            .set_speed(&mut state, fieldname::EDGE_SPEED, &speed)
            .unwrap();
        state_model
            .set_energy(&mut state, fieldname::EDGE_ENERGY_ELECTRIC, &base_energy)
            .unwrap();

        let tree = SearchTree::default();
        // Edge 99 is not in stop_edges
        let (src, edge_non_stop, dst) = mock_trajectory(99);
        let label = Label::Vertex(src.vertex_id);
        let ctx = EdgeFrontierContext::new(&label, &src, &edge_non_stop, &dst, &tree);
        model.traverse_edge(&ctx, &mut state, &state_model).unwrap();
        assert_eq!(
            state_model
                .get_energy(&state, fieldname::EDGE_ENERGY_ELECTRIC)
                .unwrap(),
            base_energy
        );

        // Edge 5 is in stop_edges, but include_stop_penalty = false
        let disabled_model = TransitStopPenaltyModel::new(
            VehicleStopMetadata::Bev {
                mass_estimate: mass,
                energy_unit: EnergyUnit::KilowattHours,
                battery_capacity,
                starting_soc: Ratio::new::<uom::si::ratio::percent>(100.0),
                include_trip_energy: true,
            },
            stop_edges,
            false,
        );
        let (src, edge_stop, dst) = mock_trajectory(5);
        let ctx_stop = EdgeFrontierContext::new(&label, &src, &edge_stop, &dst, &tree);
        disabled_model
            .traverse_edge(&ctx_stop, &mut state, &state_model)
            .unwrap();
        assert_eq!(
            state_model
                .get_energy(&state, fieldname::EDGE_ENERGY_ELECTRIC)
                .unwrap(),
            base_energy
        );
    }

    /// Mock upstream powertrain model to verify topological sort ordering.
    struct MockPowertrainModel {
        is_bev: bool,
    }

    impl TraversalModel for MockPowertrainModel {
        fn name(&self) -> String {
            "Mock Powertrain Model".to_string()
        }

        fn input_features(&self) -> Vec<InputFeature> {
            vec![
                InputFeature::Distance {
                    name: String::from(fieldname::EDGE_DISTANCE),
                    unit: None,
                },
                InputFeature::Speed {
                    name: String::from(fieldname::EDGE_SPEED),
                    unit: None,
                },
            ]
        }

        fn output_features(&self) -> Vec<(String, StateVariableConfig)> {
            if self.is_bev {
                vec![
                    (
                        String::from(fieldname::EDGE_ENERGY_ELECTRIC),
                        StateVariableConfig::Energy {
                            initial: Energy::ZERO,
                            accumulator: false,
                            output_unit: Some(EnergyUnit::KilowattHours),
                        },
                    ),
                    (
                        String::from(fieldname::TRIP_ENERGY_ELECTRIC),
                        StateVariableConfig::Energy {
                            initial: Energy::ZERO,
                            accumulator: true,
                            output_unit: Some(EnergyUnit::KilowattHours),
                        },
                    ),
                    (
                        String::from(fieldname::TRIP_SOC),
                        StateVariableConfig::Ratio {
                            initial: Ratio::new::<uom::si::ratio::percent>(100.0),
                            accumulator: true,
                            output_unit: Some(RatioUnit::Percent),
                        },
                    ),
                    (
                        String::from(fieldname::BATTERY_CAPACITY),
                        StateVariableConfig::Energy {
                            initial: Energy::new::<uom::si::energy::kilowatt_hour>(500.0),
                            accumulator: false,
                            output_unit: Some(EnergyUnit::KilowattHours),
                        },
                    ),
                ]
            } else {
                vec![
                    (
                        String::from(fieldname::EDGE_ENERGY_LIQUID),
                        StateVariableConfig::Energy {
                            initial: Energy::ZERO,
                            accumulator: false,
                            output_unit: Some(EnergyUnit::GallonsDieselEquivalent),
                        },
                    ),
                    (
                        String::from(fieldname::TRIP_ENERGY_LIQUID),
                        StateVariableConfig::Energy {
                            initial: Energy::ZERO,
                            accumulator: true,
                            output_unit: Some(EnergyUnit::GallonsDieselEquivalent),
                        },
                    ),
                ]
            }
        }

        fn traverse_edge(
            &self,
            _ctx: &EdgeFrontierContext,
            _state: &mut Vec<StateVariable>,
            _state_model: &StateModel,
        ) -> Result<(), TraversalModelError> {
            Ok(())
        }

        fn estimate_traversal(
            &self,
            _od: (&Vertex, &Vertex),
            _state: &mut Vec<StateVariable>,
            _tree: &SearchTree,
            _state_model: &StateModel,
        ) -> Result<(), TraversalModelError> {
            Ok(())
        }
    }

    struct MockSourceModel;

    impl TraversalModel for MockSourceModel {
        fn name(&self) -> String {
            "Mock Source Model".to_string()
        }

        fn input_features(&self) -> Vec<InputFeature> {
            vec![]
        }

        fn output_features(&self) -> Vec<(String, StateVariableConfig)> {
            vec![
                (
                    String::from(fieldname::EDGE_DISTANCE),
                    StateVariableConfig::Distance {
                        initial: Length::ZERO,
                        accumulator: false,
                        output_unit: None,
                    },
                ),
                (
                    String::from(fieldname::EDGE_SPEED),
                    StateVariableConfig::Speed {
                        initial: Velocity::ZERO,
                        accumulator: false,
                        output_unit: None,
                    },
                ),
            ]
        }

        fn traverse_edge(
            &self,
            _ctx: &EdgeFrontierContext,
            _state: &mut Vec<StateVariable>,
            _state_model: &StateModel,
        ) -> Result<(), TraversalModelError> {
            Ok(())
        }

        fn estimate_traversal(
            &self,
            _od: (&Vertex, &Vertex),
            _state: &mut Vec<StateVariable>,
            _tree: &SearchTree,
            _state_model: &StateModel,
        ) -> Result<(), TraversalModelError> {
            Ok(())
        }
    }

    #[test]
    fn test_topological_sort_places_stop_penalty_after_powertrain() {
        for is_bev in [true, false] {
            let vehicle = if is_bev {
                VehicleStopMetadata::Bev {
                    mass_estimate: Mass::new::<uom::si::mass::pound>(40_000.0),
                    energy_unit: EnergyUnit::KilowattHours,
                    battery_capacity: Energy::new::<uom::si::energy::kilowatt_hour>(500.0),
                    starting_soc: Ratio::new::<uom::si::ratio::percent>(100.0),
                    include_trip_energy: true,
                }
            } else {
                VehicleStopMetadata::Ice {
                    mass_estimate: Mass::new::<uom::si::mass::pound>(30_000.0),
                    energy_unit: EnergyUnit::GallonsDieselEquivalent,
                    include_trip_energy: true,
                }
            };
            let stop_penalty: Arc<dyn TraversalModel> =
                Arc::new(TransitStopPenaltyModel::new(vehicle, HashSet::new(), true));
            let powertrain: Arc<dyn TraversalModel> = Arc::new(MockPowertrainModel { is_bev });
            let source: Arc<dyn TraversalModel> = Arc::new(MockSourceModel);

            // Even if stop_penalty is provided before powertrain in the list,
            // topological_dependency_sort must place powertrain before stop_penalty.
            let models = vec![stop_penalty, powertrain, source];
            let sorted =
                topological_dependency_sort(&models).expect("topological sort should succeed");

            let names: Vec<String> = sorted.iter().map(|m| m.name()).collect();
            let pt_idx = names
                .iter()
                .position(|n| n == "Mock Powertrain Model")
                .unwrap();
            let sp_idx = names
                .iter()
                .position(|n| n == "Transit Stop Penalty Traversal Model")
                .unwrap();
            assert!(
                pt_idx < sp_idx,
                "Expected powertrain model (idx {pt_idx}) before stop penalty model (idx {sp_idx}), got {names:?}"
            );

            // Also verify StateModel::empty().register(...) succeeds without feature overwrite conflicts
            let output_features: Vec<(String, StateVariableConfig)> = sorted
                .iter()
                .flat_map(|m| m.output_features())
                .collect::<HashMap<_, _>>()
                .into_iter()
                .collect();
            StateModel::empty()
                .register(vec![], output_features)
                .expect("StateModel registration should succeed without conflicts");
        }
    }
}
