

import matplotlib.pyplot as plt
import numpy as np

def plot_train_trend(reward_array : np.ndarray, episode_num : int, policy_name : str) :
    fig, axes = plt.subplots(nrows = 1, ncols = 2, figsize = (20, 5))

    axes[0].plot(np.array(reward_array))
    axes[0].set_xlabel("Episode Idx")
    axes[0].set_ylabel("Reward")
    axes[0].set_title("Reward During Training")
    axes[0].grid(True)
    
    mean_rewards = np.zeros(episode_num)
    for t in range(episode_num):
            mean_rewards[t] = np.mean(reward_array[max(0, t-100):(t+1)])
    axes[1].plot(mean_rewards)
    axes[1].set_xlabel("Episode Idx")
    axes[1].set_ylabel("Avg Reward - 100 Episodes")
    axes[1].set_title("Avg Reward Trend During Training")
    axes[1].grid(True)

    fig.suptitle(f"{policy_name} - Training")
    plt.tight_layout()
    plt.show()
    plt.clf()

## Non avendo molto senso l'interpolazione, ma trovando troppo confusionario lo scatter plot, la connessione tra i punti è stata
## rappresentata usando una linea con tratteggio.
def plot_test_trend(policy_trend_dicts : dict[str, np.ndarray]) :

    plt.figure(figsize = (15,5))

    for policy_name, reward_array in policy_trend_dicts.items() :
        plt.plot(reward_array, label = policy_name, marker = "o", linestyle = "--")

        cumAvg = np.cumsum(reward_array) / np.arange(1, len(reward_array) + 1)
        plt.plot(cumAvg, label = policy_name + " - Cum Reward Avg")

    plt.legend()
    plt.grid(True, axis = "y")
    plt.ylabel("Reward")
    plt.xlabel("Attempt Index")
    plt.title(f"Testing Trend")
    plt.tight_layout()
    plt.show()
    plt.clf()