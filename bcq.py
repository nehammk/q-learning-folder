import gymnasium as gym
import pickle
import numpy as np
import d3rlpy

dataset = []

def basic_policy(obs):
    angle = obs[2]
    return 0 if angle == 0 else 1

env = gym.make('CartPole-v1')
totals = []
with env:
    for episode in range(50):
        print(f'Episode: {episode}')
        episode_reward = 0
        obs = env.reset()[0]
        for step in range(50):
            action = basic_policy(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            dataset.append({
                'state': obs,
                'action': action,
                'reward': reward,
                'next_state': next_obs,
                'done': terminated,
            })
            obs = next_obs
            if terminated:
                obs = env.reset()[0]
                break
        totals.append(episode_reward)
    env.close()

with open('cart_pole.pickle', 'wb') as f:
    pickle.dump(dataset, f)
print(totals)

with open('cart_pole.pickle', 'rb') as f:
    dataset = pickle.load(f)

states      = np.array([d['state']      for d in dataset])
actions     = np.array([d['action']     for d in dataset])
rewards     = np.array([d['reward']     for d in dataset])
next_states = np.array([d['next_state'] for d in dataset])
dones       = np.array([d['done']       for d in dataset])

d3_dataset = d3rlpy.dataset.MDPDataset(
    observations=states,
    actions=actions,
    rewards=rewards,
    terminals=dones,
)
bcq = d3rlpy.algos.DiscreteBCQ(
    d3rlpy.algos.DiscreteBCQConfig(gamma=0.99),
    device='cpu',
    enable_ddp=False,
)
bcq.fit(d3_dataset, n_steps=10000)

bcq.save_model('bcq_cartpole.pt')
print("Training complete!")