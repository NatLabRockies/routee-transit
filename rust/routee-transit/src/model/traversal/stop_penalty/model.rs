use routee_compass_core::{
    algorithm::search::SearchTree,
    model::{
        network::{Edge, EdgeId, Vertex},
        state::{InputFeature, StateModel, StateVariable, StateVariableConfig},
        traversal::{EdgeFrontierContext, TraversalModel, TraversalModelError},
        unit::RatioUnit,
    },
};
use routee_compass_powertrain::model::{energy_model_ops, fieldname};
use std::collections::HashSet;
use uom::{si::f64::Energy, ConstZero};

use crate::model::traversal::stop_penalty::VehicleStopMetadata;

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
                starting_soc,
                battery_capacity,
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
                // Get total edge energy (base + stop penalty) to apply SOC update once
                let total_edge_energy =
                    state_model.get_energy(state, fieldname::EDGE_ENERGY_ELECTRIC)?;
                // Recalculate SOC with combined energy from pre-edge state to avoid double-clamping
                let final_soc = energy_model_ops::update_soc_percent(
                    *starting_soc,
                    total_edge_energy,
                    *battery_capacity,
                )?;
                state_model.set_ratio(state, fieldname::TRIP_SOC, &final_soc)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use routee_compass_core::model::{
        label::Label,
        traversal::default::combined::combined_ops::topological_dependency_sort,
        unit::{EnergyUnit, SpeedUnit},
    };
    use std::{collections::HashMap, sync::Arc};
    use uom::si::f64::{Length, Mass, Ratio, Velocity};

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

    #[test]
    fn test_bev_regeneration_at_capacity_no_double_clamping() {
        // Regression test for issue where calling update_soc_percent twice would clamp
        // at the boundary, preventing proper accounting of regenerative energy at full charge.
        // With a 500 kWh battery at 100% SOC, −2 kWh base energy and 0.25 kWh stop penalty
        // should leave 99.95% SOC instead of 100% (double-clamped).

        let mass = Mass::new::<uom::si::mass::pound>(40_000.0);
        let battery_capacity = Energy::new::<uom::si::energy::kilowatt_hour>(500.0);
        let starting_soc = Ratio::new::<uom::si::ratio::percent>(100.0);
        let stop_edges = HashSet::from([EdgeId(42)]);

        let model = TransitStopPenaltyModel::new(
            VehicleStopMetadata::Bev {
                mass_estimate: mass,
                energy_unit: EnergyUnit::KilowattHours,
                battery_capacity,
                starting_soc,
                include_trip_energy: true,
            },
            stop_edges,
            true,
        );

        let state_model = bev_state_model(&model, battery_capacity);
        let mut state = state_model.initial_state(None).unwrap();

        // Set up edge with low speed for small stop penalty
        let speed = Velocity::new::<uom::si::velocity::meter_per_second>(2.0);

        // Base energy: -2 kWh (regenerative braking scenario)
        let base_energy = Energy::new::<uom::si::energy::kilowatt_hour>(-2.0);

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
            .set_ratio(&mut state, fieldname::TRIP_SOC, &starting_soc)
            .unwrap();

        let tree = SearchTree::default();
        let (src, edge, dst) = mock_trajectory(42);
        let label = Label::Vertex(src.vertex_id);
        let ctx = EdgeFrontierContext::new(&label, &src, &edge, &dst, &tree);

        model.traverse_edge(&ctx, &mut state, &state_model).unwrap();

        // Stop penalty KE = 0.5 * 40,000 lbs * (2 m/s)^2
        let expected_ke: Energy = 0.5 * mass * speed * speed;
        // Combined energy should be base + stop penalty
        let expected_total = base_energy + expected_ke;

        let final_soc = state_model.get_ratio(&state, fieldname::TRIP_SOC).unwrap();

        // The correct behavior: apply base (-2 kWh) and stop penalty together
        // from the starting SOC (100%), not separately.
        let expected_soc =
            energy_model_ops::update_soc_percent(starting_soc, expected_total, battery_capacity)
                .unwrap();

        assert!(
            (final_soc.get::<uom::si::ratio::percent>()
                - expected_soc.get::<uom::si::ratio::percent>())
            .abs()
                < 1e-9,
            "Expected SOC {:.4}%, got {:.4}%. With double-clamping, regenerative energy would be lost.",
            expected_soc.get::<uom::si::ratio::percent>(),
            final_soc.get::<uom::si::ratio::percent>()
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
                            output_unit: Some(RatioUnit::default()),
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
