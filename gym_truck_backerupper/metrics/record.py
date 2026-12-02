import dataclasses as _dataclasses

@_dataclasses.dataclass(frozen=True)
class TrainingEpisodeRecord:
    episode_id: int
    
    reward: float
    loss: float
    
    was_success: bool
    cause_of_failure: str
    
    precision: float
    stability: float


