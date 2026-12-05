from .episodes_file import TrainingEpisodesMetricsFile
from .episodes_directory import TrainingEpisodesMetricsDirectory

import os as _os
import pathlib as _pathlib

class TrainingMethodMetricsDirectory:
    def __init__(self, training_name: str, path: _pathlib.Path) -> None:
        _os.makedirs(path, exist_ok=True)
        self.__episodes_file = TrainingEpisodesMetricsFile(training_name, path / "episodes_results.csv")
        self.__episodes_directory = TrainingEpisodesMetricsDirectory(training_name, path / "episodes")
    
    @property
    def episodes_file(self) -> TrainingEpisodesMetricsFile:
        return self.__episodes_file
    
    @property
    def episodes_directory(self) -> TrainingEpisodesMetricsDirectory:
        return self.__episodes_directory

