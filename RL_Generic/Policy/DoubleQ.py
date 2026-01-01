from RL_Generic.Policy.AbsPolicy import Policy
import numpy as np
from RL_Generic.QFunction.QFunction import QFunction
from scipy.special import softmax
from RL_Generic.StateWrapper import State
import copy


class DoubleQ(Policy) :

    def __init__(self, alpha : float, gamma : float, explore_perc : float, q_function : QFunction, policy_seed : int, first_epsilon : float, last_epsilon : float) -> None :
        super().__init__(alpha, gamma, explore_perc, policy_seed, q_function)
        self.seed : int = policy_seed
        self.first_epsilon : float = first_epsilon
        self.last_epsilon : float = last_epsilon
        self.epsilon : float = first_epsilon

        self.q_1 : QFunction = copy.deepcopy(q_function)
        self.q_2 : QFunction = copy.deepcopy(q_function)

        self.explore_rng : np.random.Generator = np.random.default_rng(policy_seed)
        self.action_choose_rng : np.random.Generator = np.random.default_rng(policy_seed)

        self.function_chooser : np.random.Generator = np.random.default_rng(policy_seed)

    def choose_action(self, state : State, training : bool) -> int :
        if (not training) :
            return int(np.argmax(self.q_1.get_values(state) + self.q_2.get_values(state)))
        
        if (self.explore_rng.random() < self.epsilon) :
            return int(self.action_choose_rng.choice(self.q_1.action_space))
        else :
            return int(np.argmax(self.q_1.get_values(state) + self.q_2.get_values(state)))


    def update_policy(self, state : State, action : int | float, reward : float, next_state : State, terminated : bool) -> None :
        to_update : QFunction = None
        other : QFunction = None
        if (self.function_chooser.random() < 0.5) :
            to_update = self.q_1
            other = self.q_2
        else :
            to_update = self.q_2
            other = self.q_1

        target : float = reward
        if (not terminated) :
            next_action : int = int(np.argmax(to_update.get_values(next_state)))
            target += self.gamma * other.get_value(next_state, next_action)
        to_update.update_function(state, action, reward, next_state, terminated, self.alpha, self.gamma, target)


    def update_params(self, total_episode_num : int, current_episode_idx : int, train_tune_episode_num_ratio : float = 1.0) -> None :
        explore_episode_num : int = int(total_episode_num * train_tune_episode_num_ratio * self.explore_perc)
        if (current_episode_idx < explore_episode_num) :
            self.epsilon = self.first_epsilon - (current_episode_idx / explore_episode_num) * (self.first_epsilon - self.last_epsilon)
        else :
            self.epsilon = self.last_epsilon