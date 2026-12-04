use crate::model::traversal::stop_penalty::TransitStopPenaltyBuilder;
use routee_compass::app::compass::BuilderRegistration;
use std::rc::Rc;

pub const BUILDER_REGISTRATION: BuilderRegistration = BuilderRegistration(|builders| {
    builders.add_traversal_model(
        "transit_stop_penalty".to_string(),
        Rc::new(TransitStopPenaltyBuilder {}),
    );
    builders.add_traversal_model(
        "transit_speed".to_string(),
        Rc::new(TransitSpeedModelBuilder {}) as Rc<dyn TraversalModelBuilder>,
    );
    Ok(())
});
