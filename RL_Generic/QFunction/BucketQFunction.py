from RL_Generic.QFunction.QFunction import QFunction
import numpy as np
from dataclasses import dataclass
from RL_Generic.StateWrapper import StateInfo, State

class BucketQFunction(QFunction) :

    def __init__(self, action_space : int, states_info : list[StateInfo], cont_states_bins : dict[str, int] = {}) -> None :
        super().__init__(action_space=action_space)
        
        state_dims : list[int] = []

        ## Taking the discrete states dimension
        ## Taking the number of bins for continuous states
        for state_info in states_info :
            if state_info.is_continuous :
                state_dims.append(cont_states_bins[state_info.state_name])
            else :
                state_dims.append(state_info.state_range)
        ## Adding the action space dimension
        state_dims = state_dims + [action_space]

        self.q : np.ndarray = np.zeros(state_dims)

        self.space_lin_dict : dict[str, np.ndarray] = {}
        for state_info in states_info :
            if state_info.is_continuous :
                num_bins : int = cont_states_bins[state_info.state_name]
                self.space_lin_dict[state_info.state_name] = np.linspace(
                    state_info.state_range[0], 
                    state_info.state_range[1], 
                    num_bins + 1
                )

    def update_function(self, current_state : State, action : int | float, reward : float, next_state : State, terminated : bool, alpha : float, gamma : float, target_value : float) -> None :
        current_state_slots : tuple[int, ...] = self._compute_slots(current_state)
        increment : float = alpha * (target_value - self.get_value(current_state, action))

        self.q[current_state_slots + (action,)] += increment
    
    def get_value(self, state : State, action : int | float) -> float :
        current_state_slots : tuple[int, ...] = self._compute_slots(state)
        return self.q[current_state_slots + (action,)]
    
    def get_values(self, state : State) -> np.ndarray :
        current_state_slots : tuple[int, ...] = self._compute_slots(state)
        return self.q[current_state_slots + (slice(None),)]

    def _compute_slots(self, state : State) -> tuple[int, ...] :
        slot_list : list[int] = []
        for state_name in state.get_names() :
            if state_name in self.space_lin_dict :
                lin_space : np.ndarray = self.space_lin_dict[state_name]
                slot : int = np.digitize(state.get_state_value(state_name), lin_space, right=True) - 1
                slot = np.clip(slot, 0, len(lin_space) - 2)
                slot_list.append(int(slot))
            else :
                slot_list.append(int(state.get_state_value(state_name)))
        return tuple(slot_list)