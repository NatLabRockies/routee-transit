use crate::model::traversal::transit_energy_model_builder::TransitEnergyModelBuilder;
use crate::model::traversal::transit_stop_penalty_model::TransitStopPenaltyBuilder;
use crate::model::traversal::transit_traversal::TransitTraversalBuilder;
use routee_compass::app::compass::BuilderRegistration;
use std::rc::Rc;

pub const BUILDER_REGISTRATION: BuilderRegistration = BuilderRegistration(|builders| {
    builders.add_traversal_model("transit".to_string(), Rc::new(TransitTraversalBuilder {}));
    builders.add_traversal_model(
        "transit_energy".to_string(),
        Rc::new(TransitEnergyModelBuilder {}),
    );
    builders.add_traversal_model(
        "transit_stop_penalty".to_string(),
        Rc::new(TransitStopPenaltyBuilder {}),
    );
    Ok(())
});
