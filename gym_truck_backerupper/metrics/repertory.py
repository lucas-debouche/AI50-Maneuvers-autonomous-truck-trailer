import abc as _abc

import typing as _typing

_D = _typing.TypeVar("_D")
_K = _typing.TypeVar("_K")

class TrainingMetricsRepertory(_typing.Generic[_D, _K], _abc.ABC):
    def __init__(self) -> None:
        self.__cache: dict[_K, _D] = {}
        
    def register_element(self, key: _K, document: _D) -> None:
        self.__cache[key] = document
    
    @_abc.abstractmethod
    def _new_element(self, key: _K) -> _D:
        ...
    
    def get_element(self, key: _K) -> _D:
        if not key in self.__cache:
            self.__cache[key] = self._new_element(key)
        
        return self.__cache[key]
    
    def knows_element(self, key: _K) -> bool:
        return key in self.__cache
    
