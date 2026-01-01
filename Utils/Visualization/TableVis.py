from rich.table import Table
from rich.console import Console
import numpy as np
import scipy.stats as st
from Tuning.ParamsWrapper import ParamsWrapper

def buildTable(testName : str, headerList : list[str]) -> Table:
    table = Table(title = testName)
    for i in range(0, len(headerList)) :
        table.add_column(headerList[i])
    return table

def drawParamsTable(policy_params_dict : dict[str, ParamsWrapper], justifyDict : dict[str, bool]) :
    for policy_name, params_wrapper in policy_params_dict :
        policy_params_dict[policy_name] = [policy_params_dict[policy_name].get_param_value(param_name) for param_name in policy_params_dict[policy_name].get_param_names()]
    params_names = list(policy_params_dict.keys())
    params_names.sort()
    headerList = ["LearnerName"] + params_names
    justifyList = [False] + [justifyDict.get(name, False) for name in params_names]
    table = buildTable("Best Params", headerList, justifyList)
    for key in policy_params_dict :
        row = [key] + [str(policy_params_dict[key][i]) for i in range(len(policy_params_dict[key]))]
        table.add_row(row)

    Console().print(table)

def drawTestTable(policy_trend_dicts : dict[str, np.ndarray]) :
    table = buildTable(f"Testing Reward Info", ["LearnerName", "Avg Reward", "Reward Std Dev", "Confidence Interval 95%"], [False, True, True, True])
    for policy_name, rewardArray in policy_trend_dicts.items() :
        confidenceInterval = st.t.interval(
            confidence = 0.95,
            df = len(rewardArray) - 1,
            loc=np.mean(rewardArray), 
            scale=st.sem(rewardArray)
        )
        confidenceString = str(confidenceInterval[0]) + " / " + str(confidenceInterval[1])
        table.add_row(policy_name, str(rewardArray.mean()), str(rewardArray.std()), confidenceString)
    
    Console().print(table)