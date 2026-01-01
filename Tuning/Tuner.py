import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, Type, List, Union

from RL_Generic.Agent import ProblemInfo, TunableAgent
from RL_Generic.QFunction.BucketQFunction import BucketQFunction


from multiprocessing import Pool
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

import optuna
import os


class Tuner(ABC):
    def __init__(self) -> None:
        pass

    # @abstractmethod
    # def objective(self, params: dict[str, float]) -> float:
    #     ...

    @abstractmethod
    def objective(self, trial: optuna.Trial) -> float:
        ...

    # def tune(
    #     self,
    #     calls: int,
    #     random_state: Optional[Union[int, np.random.Generator]],
    #     space: Sequence[Dimension],
    #     jobs_num: int,
    # ) -> List[float]:

    #     params_names = [dim.name for dim in space]
    #     optimizer = Optimizer(dimensions=space, random_state=random_state)

    #     for i in range(calls // jobs_num):
    #         print(f"Step >>> {i}")
    #         x = optimizer.ask(n_points=jobs_num)  # x is a list of n_points points

    #         y = Parallel(n_jobs=jobs_num)(
    #             delayed(self.objective)(dict(zip(params_names, params))) for params in x
    #         )
    #         optimizer.tell(x, y)

    #         best_idx = int(np.argmin(optimizer.yi))
    #         print(f"Best Value So Far >>> {optimizer.yi[best_idx]}")
    #         print(f"Best Params So Far >>> {optimizer.Xi[best_idx]}")
    #         print()

    #     best_idx = int(np.argmin(optimizer.yi))
    #     print(f"Best Value >>> {optimizer.yi[best_idx]}")
    #     print(f"Best Params >>> {optimizer.Xi[best_idx]}")
    #     print()
    #     print()

    #     return dict(zip(params_names, optimizer.Xi[best_idx]))

    def do_tuning(self, points_per_job : int, child_seed : int) -> None :
        sampler = optuna.samplers.TPESampler(seed = child_seed)
        study = optuna.create_study(
            study_name="journal_storage_multiprocess",
            storage=JournalStorage(JournalFileBackend(file_path="./journal.log")),
            load_if_exists=True, # Useful for multi-process or multi-node optimization.
            sampler=sampler,
            direction="maximize",
            pruner=optuna.pruners.MedianPruner(), # Pruner is optional.
        )
        study.optimize(self.objective, n_trials=points_per_job)

        return study.best_params, study.best_value

        pass

    def tune(
        self,
        num_points: int,
        random_state: Optional[Union[int, np.random.Generator]],
        jobs_num: int,
    ) -> List[float]:

        if os.path.exists("./journal.log"):
            os.remove("./journal.log")
        seed_sequence = np.random.SeedSequence(random_state)
        child_seeds = seed_sequence.generate_state(jobs_num)

        base = num_points // jobs_num
        remainder = num_points % jobs_num

        # lista dei punti per ogni job
        points_per_job = [
            base + (1 if i < remainder else 0)
            for i in range(jobs_num)
        ]

        args = [
            (points_per_job[i], child_seeds[i])
            for i in range(jobs_num)
        ]

        with Pool(processes=jobs_num) as pool:
            results =pool.starmap(self.do_tuning, args)

        best_params, best_value = max(results, key=lambda x: x[1])

        

        return best_params


class BucketTuner(Tuner):
    def __init__(
        self,
        problem_info: ProblemInfo,
        policy_class: Type,
        cont_states_bins: Optional[Dict[str, int]],
        total_train_episodes_num: int,
        tune_train_episodes_num : int,
        tune_test_episodes_num: int,
        tune_step_episodes_num: int,
        train_seed: int,
        tune_seed: int,
        policy_seed: int,
        hyperparams_spaces: dict[str]
        
    ) -> None:
        self.problem_info = problem_info
        self.cont_states_bins = cont_states_bins if cont_states_bins is not None else {}
        self.policy_class = policy_class
        self.total_train_episodes_num = total_train_episodes_num
        self.tune_train_episodes_num = tune_train_episodes_num
        self.tune_test_episodes_num = tune_test_episodes_num
        self.tune_step_episodes_num = tune_step_episodes_num
        self.train_seed = train_seed
        self.tune_seed = tune_seed
        self.policy_seed = policy_seed
        self.hyperparams_spaces = hyperparams_spaces

    def objective(self, trial: optuna.Trial) -> float:
        params_dict = {}
        for hypparam_name, hyperparam_space in self.hyperparams_spaces.items():
            if isinstance(hyperparam_space, list):
                params_dict[hypparam_name] = trial.suggest_categorical(hypparam_name, hyperparam_space)
            elif isinstance(hyperparam_space, tuple):
                params_dict[hypparam_name] = trial.suggest_float(hypparam_name, hyperparam_space[0], hyperparam_space[1])
        
        q_function = BucketQFunction(
            self.problem_info.action_space,
            self.problem_info.states_info,
            cont_states_bins=self.cont_states_bins,
        )
        policy = self.policy_class(
            policy_seed=self.policy_seed,
            q_function=q_function,
            **params_dict,
        )
        agent = TunableAgent(
            problem_name=self.problem_info.problem_name,
            policy=policy,
            states_info=self.problem_info.states_info,
            additional_problem_info=self.problem_info.additional_problem_info,
        )
        for step_idx in range(int (self.tune_train_episodes_num / self.tune_step_episodes_num)) :
            agent.tune(
                tune_tot_episodes_num = self.tune_train_episodes_num,
                tune_step_episodes_num = self.tune_step_episodes_num,
                train_seed = self.train_seed,
                train_tune_episodes_num_ratio = self.total_train_episodes_num / self.tune_train_episodes_num,
            )
            seed_sequence = np.random.SeedSequence(self.tune_seed)
            child_seeds = seed_sequence.generate_state(5)
            tot = 0
            for cs in child_seeds:
                tune_reward_array = agent.test(self.tune_test_episodes_num, int(cs), False)
                array_avg = tune_reward_array.mean()
                tot += array_avg
            array_avg = tot / len(child_seeds)
            obj_value = float(array_avg)
            trial.report(obj_value, step_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return obj_value