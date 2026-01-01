from RL_Generic.Policy.AbsPolicy import Policy
import gymnasium as gym
import numpy as np
from RL_Generic.StateWrapper import StateInfo, State
from dataclasses import dataclass
from gymnasium.wrappers import RecordVideo


class ProblemInfo :
    def __init__(self, problem_name : str, action_space : int | list[float], states_info : list[StateInfo], additional_problem_info : dict = {}) -> None :
        self.problem_name = problem_name
        self.action_space = action_space
        self.states_info = states_info
        self.additional_problem_info = additional_problem_info


class Agent() :

    def __init__(self, problem_name : str, policy : Policy, states_info : list[StateInfo], additional_problem_info : dict = {}) -> None :
        self.problem_name : str = problem_name
        self.policy : Policy = policy
        self.state_info : list[StateInfo] = states_info
        self.additional_problem_info : dict = additional_problem_info


    def one_episode(self, env : gym.Env, training : bool) -> float:
        current_state : State = State(self.state_info, env.reset()[0])
        done : bool = False
        total_reward : float = 0
        while (not done) :
            action : int = self.policy.choose_action(current_state, training)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state : State = State(self.state_info, next_state)

            done = terminated or truncated
            if training :
                self.policy.update_policy(current_state, action, reward, next_state, terminated)

            current_state = next_state
            total_reward += reward
            
        return total_reward


    def train(self, episode_num : int, seed : int) -> np.ndarray :
        env : gym.Env = gym.make(id = self.problem_name, **self.additional_problem_info)

        env.reset(seed = seed)
        env.action_space.seed(seed = seed)

        reward_array : np.ndarray = np.zeros(episode_num)
        for episode_idx in range(0, episode_num) :
            episode_reward : float = self.one_episode(env = env, training = True)

            reward_array[episode_idx] = episode_reward

            self.policy.update_params(episode_num, episode_idx)

            if episode_idx % 100 == 0 :
                print(f"Episode {episode_idx} >> Avg Reward So Far : {reward_array[episode_idx - 100 + 1 : episode_idx + 1].mean()}")

        env.close()

        return reward_array
    

    def test(self, episode_num : int, seed : int, display : bool) -> np.ndarray :
        env : gym.Env = gym.make(id = self.problem_name, render_mode = "rgb_array" if display else None, **self.additional_problem_info)
        env.reset(seed = seed)
        env.action_space.seed(seed = seed)
        if display :
            env = RecordVideo(env, video_folder = "./videos/", name_prefix = "test_video", episode_trigger = lambda x: True)
        
        reward_array : np.ndarray = np.zeros(episode_num)
        for episode_idx in range(0, episode_num) :
            episode_reward : float = self.one_episode(env, False)
            reward_array[episode_idx] = episode_reward

        env.close()

        return reward_array
    
class TunableAgent(Agent) :
    def __init__(self, problem_name : str, policy : Policy, states_info : list[StateInfo], additional_problem_info : dict = {}) -> None :
        super().__init__(problem_name, policy, states_info, additional_problem_info)
        self.env : gym.Env | None = None
        self.tune_started : bool = False
        self.curr_tune_episode_idx : int = 0
        self.reward_array : np.ndarray | None = None

    def tune(
        self, 
        tune_tot_episodes_num : int, 
        tune_step_episodes_num : int,
        train_seed : int, 
        train_tune_episodes_num_ratio : float, 
    ) -> np.ndarray :
        if not self.tune_started :
            self.tune_started = True
            self.curr_tune_episode_idx = 0
            self.env : gym.Env = gym.make(id = self.problem_name, **self.additional_problem_info)

            self.env.reset(seed = train_seed)
            self.env.action_space.seed(seed = train_seed)

            self.reward_array : np.ndarray = np.zeros(tune_tot_episodes_num)

        max_episode_idx = min(self.curr_tune_episode_idx + tune_step_episodes_num, tune_tot_episodes_num)
        for tune_episode_idx in range(self.curr_tune_episode_idx, max_episode_idx) :
            episode_reward : float = self.one_episode(env = self.env, training = True)
            self.reward_array[tune_episode_idx] = episode_reward
            self.policy.update_params(tune_tot_episodes_num, tune_episode_idx, train_tune_episodes_num_ratio)

        self.curr_tune_episode_idx = tune_episode_idx

        return self.reward_array