from .objects import TrainingEpisodeStepMetrics

import typing as _typing

class TrainingEpisodeStepsMetricsDocument:
    def __init__(self, training_name: str, episode_id: int) -> None:
        self.__training_name = training_name
        self.__episode_id = episode_id
        self.__rows: list[TrainingEpisodeStepMetrics] = []
    
    @property
    def training_name(self) -> str:
        return self.__training_name
    
    @property
    def episode_id(self) -> int:
        return self.__episode_id
    
    @property
    def all_records(self) -> _typing.Sequence[TrainingEpisodeStepMetrics]:
        return self.__rows

    def add_row(self, record: TrainingEpisodeStepMetrics):
        self.__rows.append(record)
    


