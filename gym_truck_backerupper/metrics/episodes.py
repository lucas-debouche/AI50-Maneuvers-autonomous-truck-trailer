from .objects import TrainingEpisodeMetrics

import typing as _typing

class TrainingMetricsEpisodesDocument:
    def __init__(self, training_name: str) -> None:
        self.__training_name = training_name
        self.__records: list[TrainingEpisodeMetrics] = []
        
    @property
    def training_name(self) -> str:
        return self.__training_name
    
    @property
    def all_records(self) -> _typing.Sequence[TrainingEpisodeMetrics]:
        return self.__records

    def add_record(self, record: TrainingEpisodeMetrics):
        self.__records.append(record)
    


