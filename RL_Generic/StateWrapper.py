class StateInfo :
    def __init__(self, state_name : str, is_continuous : bool, state_range : int | list[float], num_bins : int | None) :
        self.state_name = state_name
        self.is_continuous = is_continuous
        self.state_range = state_range
        self.num_bins = num_bins

class State :
    def __init__(self, states_info : list[StateInfo], state_value : int | tuple) :
        self.state_dict = {}
        if isinstance(state_value, int) :
            self.state_dict[states_info[0].state_name] = state_value
        else :
            for i in range(0, len(states_info)) :
                self.state_dict[states_info[i].state_name] = state_value[i]

    def get_state_value(self, state_name : str) :
        return self.state_dict[state_name]

    def get_names(self) :
        return list(self.state_dict.keys())