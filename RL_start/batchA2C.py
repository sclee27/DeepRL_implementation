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


class Workers:
    def __init__(self, statesize, actionsize, rollout_T, n_workers, lamda = 0.6, discount = 0.9, stepsize = 1e-4):
        self.n_workers = n_workers
        self.statesize = statesize
        self.actionsize = actionsize
        
        self.module = ActorCritic(statesize, actionsize)
        self.optimizer = optim.RMSprop(self.module.parameters(), lr=stepsize)
        # local buffer
        self.rollout_T = rollout_T
        self.replay_buffer = ReplayBuffer(rollout_T)
        # hyperparams
        self.discount = discount
        self.lamda = lamda
    # states : (n_workers, statesize)
    def act(self, states : torch.Tensor):
        assert states.shape == (self.n_workers, self.statesize)
        distribution , _ = self.module(states)
        actions = distribution.sample()
        assert actions.shape == (self.n_workers,)
        return actions
    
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
        with torch.no_grad():
            s, a, r, s_prime, done = zip(*self.replay_buffer.buffer)
            # s : (rollout_T, n_envs, statesize)
            s = torch.from_numpy(np.stack(s)).type(torch.float32)
            assert s.shape == (self.rollout_T, self.n_workers, self.statesize)
            # a : (rollout_T * n_envs)
            a = torch.from_numpy(np.stack(a)).type(torch.long).flatten()
            assert a.shape == (self.rollout_T * self.n_workers, )
            # a : (rollout_T, n_envs)
            r = torch.from_numpy(np.stack(r)).type(torch.float32)
            assert r.shape == (self.rollout_T, self.n_workers)
            # s_prime : same with s
            s_prime = torch.from_numpy(np.stack(s_prime)).type(torch.float32)
            assert s_prime.shape == s.shape
            # done : (rollout_T, n_envs)
            done = torch.from_numpy(np.stack(done)).type(torch.float32)
            assert done.shape == (self.rollout_T, self.n_workers)

        s_dist, s_values = self.module(s.view((-1, self.statesize)))
        assert s_values.shape == (self.rollout_T * self.n_workers, 1)

        with torch.no_grad():
            _, s_prime_values = self.module(s_prime.view((-1, self.statesize)))
            s_prime_values = s_prime_values.view((self.rollout_T, self.n_workers))

            target = r + self.discount * s_prime_values * (1-done)
            # To avoid redundant computation, we use the detached s_values
            estimate = s_values.detach().view((self.rollout_T, self.n_workers))

            # compute delta
            delta = target - estimate
            assert delta.shape == (self.rollout_T, self.n_workers)
            
            # initialize
            GAEs = torch.zeros(size = (self.rollout_T, self.n_workers), dtype=torch.float32)
            GAE = torch.zeros(size = (self.n_workers,), dtype=torch.float32)
            # advantage = discount-exponential sum of deltas at each step
            for idx in range(self.rollout_T - 1, -1, -1):
                GAE = GAE * self.discount * self.lamda * (1.0 - done[idx]) + delta[idx]
                # save GAE
                GAEs[idx, :] = GAE

            targets = GAEs + estimate
            if len(GAEs) > 1:
                GAEs = (GAEs - GAEs.mean(dim = 0, keepdim = True)) / (GAEs.std(dim = 0, keepdim = True) + 1e-8)

            GAEs = GAEs.flatten()
            targets = targets.flatten()
        # s_dist : (T * N, A)
        # s_values : (T * N, 1)
        # a, GAEs, targets : (T * N,)
        return s_dist, s_values, a, GAEs, targets
    '''
    Either the episode is terminated, 
    Or the episode is not terminated, but the episode's length is rollout_T.
    '''
    def learn(self):
        s_dist, s_val, a_lst, advantage_lst, target_lst = self.compute_advantage()

        log_prob_lst = s_dist.log_prob(a_lst).squeeze()
        estimate_lst = s_val.squeeze(dim = -1)

        loss = -(advantage_lst.detach() * log_prob_lst).mean() + F.smooth_l1_loss(estimate_lst, target_lst) - 0.01 * s_dist.entropy().mean()
        
        self.optimizer.zero_grad()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)

        self.optimizer.step()
        '''
        the buffer is cleared every learning step. The agent will wait n_steps till the buffer is full (or wait till termination).
        When the buffer is full, it learns with stored n transitions and flush the buffer.
        '''
        self.clear_data()



class Trainer:
    def __init__(self, env_name, n_workers, workers : Workers):
        self.env_name = env_name
        self.n_workers = n_workers
        self.workers = workers

    def train(self, n_total_updates : int, print_info = False):
        # make env
        envs = gym.make_vec(self.env_name, num_envs=self.n_workers, vectorization_mode= "sync")
        observations, info = envs.reset(seed = 42)
        # For each Episode
        for step in range(n_total_updates):
            print(step)
            # save prev state
            prev_states = observations
            # sample action
            actions = self.workers.act(torch.from_numpy(observations).type(torch.float32)).numpy()
            # env step
            observations, rewards, terminated, truncated, info = envs.step(actions)
    
            done = terminated | truncated
            # save next state
            next_states = observations
                
            # use prev_state, action, reward, next_state to train agent
            self.workers.save_data(prev_states, actions, rewards, next_states, done)
                
            if self.workers.replay_buffer.full():
                self.workers.learn()

        envs.close()
    
    def play(self, episodes : int, mode = "human"):
        self.eval_mode()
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
                action = self.workers.act(torch.from_numpy(observation).type(torch.float32).unsqueeze(dim = 0)).item()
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
        self.train_mode()
        return avg_reward
        
    def train_mode(self):
        self.workers.n_workers = self.n_workers
    def eval_mode(self):
        self.workers.n_workers = 1

if __name__ == "__main__":
    rollout = 10
    n_workers = 5
    workers = Workers(4, 2, rollout, n_workers)
    trainer = Trainer("CartPole-v1", n_workers, workers)
    trainer.train(50000)
    trainer.play(3)