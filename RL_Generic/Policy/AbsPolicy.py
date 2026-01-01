from abc import ABC, abstractmethod
import numpy as np

from RL_Generic.QFunction.QFunction import QFunction
from RL_Generic.StateWrapper import State

class Policy(ABC) :
    def __init__(self, alpha : float, gamma : float, explore_perc : float, master_seed : int, q_function : QFunction) -> None :
        self.alpha : float = alpha
        self.gamma : float = gamma
        self.explore_perc : float = explore_perc
        self.master_seed : int = master_seed

        self.q_function : QFunction = q_function

    
    @abstractmethod
    def choose_action(self, state : State, training : bool) -> int :
        pass

    @abstractmethod
    def update_policy(self, state : State, action : int | float, reward : float, next_state : State, terminated : bool) -> None :
        pass

    @abstractmethod
    def update_params(self, total_episode_num : int, current_episode_idx : int, train_tune_episode_num_ratio : float = 1.0) -> None :
        pass


    