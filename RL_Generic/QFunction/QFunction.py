from abc import ABC, abstractmethod
import numpy as np

class QFunction(ABC) :

    def __init__(self, action_space : int | list[float]) -> None :
        self.action_space : int | list[float] = action_space

    @abstractmethod
    def update_function(self, current_state, action : int | float, reward : float, next_state, terminated : bool, alpha : float, gamma : float, target_value : float) -> None :
        pass

    @abstractmethod
    def get_value(self, state, action : int | float) -> float :
        pass

    @abstractmethod
    def get_values(self, state) -> np.ndarray :
        pass