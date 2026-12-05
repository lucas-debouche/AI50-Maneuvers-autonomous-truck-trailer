from .repertory import TrainingMetricsRepertory
from .method_directory import TrainingMethodMetricsDirectory

import os as _os
import sys as _sys
import pathlib as _pathlib

class TrainingMetricsDirectory(TrainingMetricsRepertory[TrainingMethodMetricsDirectory, str]):
    def __init__(self, path: _pathlib.Path) -> None:
        super().__init__()
        
        self.__path = path
        
        _os.makedirs(path, exist_ok=True)
    
    def load_all_methods(self) -> None:
        for filename in _os.listdir(self.__path):
            training_name, file_ext = (filename.rsplit('.', 1) + [''])[:2]
            
            if file_ext.lower() == 'csv':
                try:
                    document = TrainingMethodMetricsDirectory(training_name, self.__path / filename)
                    self.register_element(training_name, document)
                
                except Exception as exc:
                    print(f"Could not read document {filename} in directory {self.__path} :", str(exc), file=_sys.stderr)
    
    def _new_element(self, key: str) -> TrainingMethodMetricsDirectory:
        return TrainingMethodMetricsDirectory(key, self.__path / (key + '.csv'))

