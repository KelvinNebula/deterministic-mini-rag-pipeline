"""Pipeline stage tracking."""

from enum import Enum
from typing import List


class PipelineStage(Enum):
    """Ordered pipeline stages."""
    INIT = "INIT"
    DOCUMENTS_LOADED = "DOCUMENTS_LOADED"
    DOCUMENTS_CHUNKED = "DOCUMENTS_CHUNKED"
    INDEX_BUILT = "INDEX_BUILT"
    RETRIEVAL_COMPLETE = "RETRIEVAL_COMPLETE"
    ANSWERS_GENERATED = "ANSWERS_GENERATED"
    EVALUATION_COMPLETE = "EVALUATION_COMPLETE"
    VALIDATION_COMPLETE = "VALIDATION_COMPLETE"
    RESULTS_FINALISED = "RESULTS_FINALISED"


# Define the exact stage order
STAGE_ORDER: List[PipelineStage] = [
    PipelineStage.INIT,
    PipelineStage.DOCUMENTS_LOADED,
    PipelineStage.DOCUMENTS_CHUNKED,
    PipelineStage.INDEX_BUILT,
    PipelineStage.RETRIEVAL_COMPLETE,
    PipelineStage.ANSWERS_GENERATED,
    PipelineStage.EVALUATION_COMPLETE,
    PipelineStage.VALIDATION_COMPLETE,
    PipelineStage.RESULTS_FINALISED,
]


class StageTracker:
    """Enforces strict stage ordering."""
    
    def __init__(self):
        self.current_stage_index = 0
        self.current_stage = STAGE_ORDER[0]
    
    def transition(self, target_stage: PipelineStage) -> None:
        """Move to the next stage in order.
        
        Args:
            target_stage: The stage to transition to.
            
        Raises:
            RuntimeError: If the stage order is violated.
        """
        target_index = STAGE_ORDER.index(target_stage)
        expected_index = self.current_stage_index + 1
        
        if target_index == self.current_stage_index:
            # Already at this stage, no error
            return
        
        if target_index != expected_index:
            raise RuntimeError(
                f"Cannot transition from {self.current_stage.value} to "
                f"{target_stage.value}. Expected next stage: "
                f"{STAGE_ORDER[expected_index].value}"
            )
        
        self.current_stage_index = target_index
        self.current_stage = target_stage
    
    def get_current_stage(self) -> PipelineStage:
        """Return the current stage."""
        return self.current_stage
    
    def is_stage_complete(self, stage: PipelineStage) -> bool:
        """Check if a stage has been completed."""
        stage_index = STAGE_ORDER.index(stage)
        return self.current_stage_index >= stage_index
