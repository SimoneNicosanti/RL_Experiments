class ParamsWrapper:
    def __init__(self):
        self.params_dict = {}
    
    def set_param_value(self, param_name: str, param_value):
        self.params_dict[param_name] = param_value

    def get_param_value(self, param_name: str):
        return self.params_dict.get(param_name, None)

    def get_param_names(self):
        names = list(self.params_dict.keys())
        names.sort()
        return names