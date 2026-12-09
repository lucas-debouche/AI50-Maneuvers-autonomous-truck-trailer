from .repertory import TrainingMetricsRepertory
from .episode_file import TrainingEpisodeFile

import os as _os
import sys as _sys
import pathlib as _pathlib

class TrainingEpisodesMetricsDirectory(TrainingMetricsRepertory[TrainingEpisodeFile, int]):
    def __init__(self, training_name: str, path: _pathlib.Path) -> None:
        super().__init__()
        
        self.__training_name = training_name
        self.__path = path
        
        _os.makedirs(path, exist_ok=True)
            
    @property
    def training_name(self) -> str:
        return self.__training_name
    
    def load_all_episodes(self) -> None:
        for filename in _os.listdir(self.__path):
            episode_id, file_ext = (filename.rsplit('.', 1) + [''])[:2]
            
            if file_ext.lower() == 'csv':
                try:
                    document = TrainingEpisodeFile(self.__training_name, int(episode_id), self.__path / filename)
                    self.register_element(int(episode_id), document)
                
                except Exception as exc:
                    print(f"Could not read document {filename} in directory {self.__path} :", str(exc), file=_sys.stderr)
    
    def _new_element(self, key: int) -> TrainingEpisodeFile:
        return TrainingEpisodeFile(self.__training_name, key, self.__path / (str(key) + '.csv'))

