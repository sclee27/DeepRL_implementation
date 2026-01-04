import numpy as np
import Box2D
import gymnasium as gym
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from collections import namedtuple, deque
import matplotlib.pyplot as plt

class ActorCritic(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.state_size = state_size
        self.action_size = action_size

        self.linear1 = nn.Linear(self.state_size, 128)
        self.linear2 = nn.Linear(128, 128)
        self.actor_head = nn.Linear(128, self.action_size)
        self.critic_head = nn.Linear(128, 1)

    def input_check(self, x : torch.Tensor):
        assert x.ndim == 2
        assert x.shape[1] == self.state_size

    def forward(self, x : torch.Tensor):
        #print("actor input : ", x.shape)
        self.input_check(x)
        output = F.relu(self.linear1(x))
        features = F.relu(self.linear2(output))
        values = self.critic_head(features)
        distribution = Categorical(logits = self.actor_head(features))
        return distribution, values
    
    
Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))

class ReplayBuffer:
    def __init__(self, n_step):
        assert n_step > 0
        self.max_rollout = n_step
        self.buffer = []

    def __len__(self):
        return len(self.buffer)
    
    def full(self):
        return len(self) == self.max_rollout
    
    def is_empty(self):
        return len(self) == 0

    def push(self, *args):
        self.buffer.append(Transition(*args))
        
    def reversed_view(self):
        if self.is_empty():
            return []
        else:
            return reversed(self.buffer)
        
    def clear(self):
        self.buffer = []


class Worker:
    def __init__(self, Module :ActorCritic, rollout_T, lamda = 0.6, discount = 0.9, stepsize = 1e-4):
        # shared parts
        self.shared_module = Module
        self.shared_optimizer = optim.RMSprop(self.shared_module.parameters(), lr=stepsize)
        # local buffer
        self.rollout_T = rollout_T
        self.replay_buffer = ReplayBuffer(rollout_T)
        # hyperparams
        self.discount = discount
        self.lamda = lamda

    def act(self, state : torch.Tensor):
        distribution , _ = self.shared_module(state)
        action = distribution.sample()
        return action.item()
    
    def save_data(self, *args):
        self.replay_buffer.push(*args)
    
    def clear_data(self):
        self.replay_buffer.clear()
        
    '''
    Advantage computation
    Called either episode unterminated, and has length of rollout T
        OR
    Called when episode terminated, has length less than T

    If terminated, the last target will bootstrap as zero.
    If not, the last target will bootstrap.
    '''
    def compute_advantage(self):
        advantages = []
        targets = []
        GAE = 0
        with torch.no_grad():
            s, a, r, s_prime, done = zip(*self.replay_buffer.buffer)

            s = torch.from_numpy(np.stack(s)).type(torch.float32)
            actions = torch.tensor(a).type(torch.long)
            r = torch.tensor(r, dtype=torch.float32)
            s_prime = torch.from_numpy(np.stack(s_prime)).type(torch.float32)
            done = torch.tensor(done, dtype=torch.float32)

        s_dist, s_values = self.shared_module(s)

        with torch.no_grad():
            _, s_prime_values = self.shared_module(s_prime)

            target = r + self.discount * s_prime_values.squeeze() * (1-done)
            # To avoid redundant computation, we use the detached s_values
            estimate = s_values.detach().squeeze()

            # compute delta
            delta = target - estimate
            length = len(delta)
            
            # advantage = discount-exponential sum of deltas at each step
            for idx in range(length-1, -1, -1):
                GAE = GAE * self.discount * self.lamda * (1-done[idx]) + delta[idx]
                # save GAE
                advantages.append(GAE)
            # reverse and turn into tensor
            advantages = list(reversed(advantages))
            advantages = torch.tensor(advantages, dtype= torch.float32)

            targets = advantages + estimate

        return s_dist, s_values, actions, advantages, targets
    '''
    Either the episode is terminated, 
    Or the episode is not terminated, but the episode's length is rollout_T.
    '''
    def learn(self):
        s_dist, s_val, a_lst, advantage_lst, target_lst = self.compute_advantage()

        log_prob_lst = s_dist.log_prob(a_lst).squeeze()
        estimate_lst = s_val.squeeze()

        loss = -(advantage_lst.detach() * log_prob_lst).mean() + F.smooth_l1_loss(estimate_lst, target_lst)
        
        self.shared_optimizer.zero_grad()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.shared_module.parameters(), 1.0)

        self.shared_optimizer.step()
        '''
        the buffer is cleared every learning step. The agent will wait n_steps till the buffer is full (or wait till termination).
        When the buffer is full, it learns with stored n transitions and flush the buffer.
        '''
        self.clear_data()



class Trainer:
    def __init__(self, env_name, worker_ID, worker : Worker):
        self.env_name = env_name
        self.ID = worker_ID
        self.worker = worker

    def train(self, episodes : int, print_info = False):
        # NotImplemented!!! self.agent.train_mode()
        # initialize variables
        steps = 0
        reward_sum = 0
        total_reward = 0
        avg_rewards = []

        # make env
        env = gym.make(self.env_name)
        observation, info = env.reset(seed = 42)
        # For each Episode
        for episode in range(episodes):
            truncated = 0
            terminated = 0
            while not (truncated or terminated):
                # save prev state
                prev_state = observation
                # sample action
                action = self.worker.act(torch.from_numpy(observation).type(torch.float32).unsqueeze(dim = 0))
                # env step
                observation, reward, terminated, truncated, info = env.step(action)
                # update step variable
                total_reward += reward
                steps += 1
    
                done = terminated or truncated
                # save next state
                next_state = observation

                # use prev_state, action, reward, next_state to train agent
                self.worker.save_data(prev_state, action, reward, next_state, done)
                
                if self.worker.replay_buffer.full():
                    self.worker.learn()

            if len(self.worker.replay_buffer):
                self.worker.learn()
                '''
                when the episode ends, if the buffer is not empty 
                agent learns with transitions that are stored, and the buffer is cleared
                (Transitions from different episodes are not mixed)
                '''
            observation, info = env.reset()
            # save variables
            reward_sum += total_reward
            # status 
            if print_info:
                print(f"Episode : {episode}")
                print(f"Steps : {steps}")
                print(f"Reward : {total_reward}")

            total_reward = 0
            steps = 0

            if (episode + 1) % 10 == 0:
                avg_reward = reward_sum/10
                avg_rewards.append(avg_reward)
                print(f"Episode   : {episode}")
                print(f"AvgReward : {avg_reward}")
                print(f"----------------------------")
                reward_sum = 0

        env.close()
        plt.plot(avg_rewards)
        plt.show()
    
    def play(self, episodes : int, mode = "human"):
        # initialize variables
        steps = 0
        reward_sum = 0
        total_reward = 0
        #NotImplemented!!! self.agent.eval_mode()

        # make env
        env = gym.make(self.env_name, render_mode = mode)
        observation, info = env.reset(seed = 42)
        # For each Episode
        for episode in range(episodes):
            truncated = 0
            terminated = 0
            while not (truncated or terminated):
                # save prev state
                prev_state = observation
                # sample action
                action = self.worker.act(torch.from_numpy(observation).type(torch.float32).unsqueeze(dim = 0))
                # env step
                observation, reward, terminated, truncated, info = env.step(action)
                # update step variable
                total_reward += reward
                steps += 1

            observation, info = env.reset()
            # save variables
            reward_sum += total_reward
            # status report
            if mode is not None:
                print(f"Episode : {episode}")
                print(f"Steps : {steps}")
                print(f"Reward : {total_reward}")

            total_reward = 0
            steps = 0

        env.close()
        # NotImplemented!!! self.agent.train_mode()
        avg_reward = reward_sum / episodes
        print(f"Avg Reward : {avg_reward}")
        return avg_reward
        

if __name__ == "__main__":
    module = ActorCritic(4, 2)
    worker = Worker(module, 10)
    trainer = Trainer("CartPole-v1", 1,  worker)
    trainer.train(3000)