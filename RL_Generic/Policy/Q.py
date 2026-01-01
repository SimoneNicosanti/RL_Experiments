from RL_Generic.Policy.AbsPolicy import Policy
import numpy as np
from RL_Generic.QFunction.QFunction import QFunction
from scipy.special import softmax
from RL_Generic.StateWrapper import State

class Q(Policy) :

    def __init__(self, alpha: float, gamma: float, explore_perc: float, policy_seed : int, q_function: QFunction) -> None :
        super().__init__(alpha, gamma, explore_perc, policy_seed, q_function)
    
    def update_policy(self, state : State, action : int | float, reward : float, next_state : State, terminated : bool) -> None :
        target : float = reward
        if (not terminated) :
            target += self.gamma * np.max(self.q_function.get_values(next_state))
        self.q_function.update_function(state, action, reward, next_state, terminated, self.alpha, self.gamma, target)


class EpsilonQ(Q) :

    def __init__(self, alpha : float, gamma : float, explore_perc : float, q_function : QFunction, policy_seed : int, first_epsilon : float, last_epsilon : float) -> None :
        super().__init__(alpha, gamma, explore_perc, policy_seed, q_function)
        self.first_epsilon : float = first_epsilon
        self.last_epsilon : float = last_epsilon
        self.epsilon : float = first_epsilon

        self.explore_rng : np.random.Generator = np.random.default_rng(policy_seed)
        self.action_choose_rng : np.random.Generator = np.random.default_rng(policy_seed)


    def choose_action(self, state : State, training : bool) -> int :
        if (not training) :
            return int(np.argmax(self.q_function.get_values(state)))
        
        if (self.explore_rng.random() < self.epsilon) :
            return int(self.action_choose_rng.choice(self.q_function.action_space))
        else :
            return int(np.argmax(self.q_function.get_values(state)))


    def update_params(self, total_episode_num : int, current_episode_idx : int, train_tune_episode_num_ratio : float = 1.0) -> None :
        explore_episode_num : int = int(total_episode_num * train_tune_episode_num_ratio * self.explore_perc)
        if (current_episode_idx < explore_episode_num) :
            self.epsilon = self.first_epsilon - (current_episode_idx / explore_episode_num) * (self.first_epsilon - self.last_epsilon)
        else :
            self.epsilon = self.last_epsilon


class TauQ(Q) :

    def __init__(self, alpha : float, gamma : float, explore_perc : float, q_function : QFunction, policy_seed : int, first_tau : float, last_tau : float) -> None :
        super().__init__(alpha, gamma, explore_perc, policy_seed, q_function)
        self.first_tau : float = first_tau
        self.last_tau : float = last_tau
        self.tau : float = first_tau

        self.action_choose_rng : np.random.Generator = np.random.default_rng(policy_seed)


    def choose_action(self, state : State, training : bool) -> int :
        if (not training) :
            return int(np.argmax(self.q_function.get_values(state)))
        distribution : np.ndarray = softmax(self.q_function.get_values(state) / self.tau)
        return int(self.action_choose_rng.choice(self.q_function.action_space, p = distribution))


    def update_params(self, total_episode_num : int, current_episode_idx : int, train_tune_episode_num_ratio : float = 1.0) -> None :
        explore_episode_num : int = int(total_episode_num * train_tune_episode_num_ratio * self.explore_perc)
        if (current_episode_idx < explore_episode_num) :
            self.tau = self.first_tau - (current_episode_idx / explore_episode_num) * (self.first_tau - self.last_tau)
        else :
            self.tau = self.last_tau