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

class SharedRMSprop(torch.optim.RMSprop):
    def __init__(self, params, lr = 1e-3):
        super().__init__(params = params, lr = lr)
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                state["step"] = 0
                state["square_avg"] = torch.zeros_like(p.data)

                state["square_avg"].share_memory_()


class Worker:
    def __init__(self, Module :ActorCritic, rollout_T, lamda = 0.6, discount = 0.9, stepsize = 1e-4):
        # shared parts
        self.shared_module = Module
        self.shared_optimizer = SharedRMSprop(self.shared_module.parameters(), lr=stepsize)

        self.local_module = ActorCritic(Module.state_size, Module.action_size)
        self.synchronize_local()
        # local buffer
        self.rollout_T = rollout_T
        self.replay_buffer = ReplayBuffer(rollout_T)
        # hyperparams
        self.discount = discount
        self.lamda = lamda

    def act(self, state : torch.Tensor):
        distribution , _ = self.local_module(state)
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
        GAE = 0
        with torch.no_grad():
            s, a, r, s_prime, done = zip(*self.replay_buffer.buffer)

            s = torch.from_numpy(np.stack(s)).type(torch.float32)
            actions = torch.tensor(a).type(torch.long)
            r = torch.tensor(r, dtype=torch.float32)
            s_prime = torch.from_numpy(np.stack(s_prime)).type(torch.float32)
            done = torch.tensor(done, dtype=torch.float32)

        s_dist, s_values = self.local_module(s)

        with torch.no_grad():
            _, s_prime_values = self.local_module(s_prime)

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
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return s_dist, s_values, actions, advantages, targets
    
    # synchronize (shared -> local)
    def synchronize_local(self):
        new_state_dict = {}
        for key, value in self.shared_module.state_dict().items():
            new_state_dict[key] = value.detach().clone()
        self.local_module.load_state_dict(new_state_dict)

    def update_shared_grads(self):
        self.shared_optimizer.zero_grad()
        for local_p, shared_p in zip(self.local_module.parameters(), self.shared_module.parameters()):
            if local_p.grad is None:
                shared_p.grad = None
            else:
                shared_p.grad = local_p.grad.detach().clone()
        self.shared_optimizer.step()
    

    '''
    Either the episode is terminated, 
    Or the episode is not terminated, but the episode's length is rollout_T.
    '''
    def learn(self):
        s_dist, s_val, a_lst, advantage_lst, target_lst = self.compute_advantage()

        log_prob_lst = s_dist.log_prob(a_lst).squeeze()
        estimate_lst = s_val.squeeze(-1)

        loss = -(advantage_lst.detach() * log_prob_lst).mean() + F.smooth_l1_loss(estimate_lst, target_lst) - 0.01 * s_dist.entropy().mean()

        # compute backward pass
        # now the clipped grads are inside self.local_module.parameters()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.local_module.parameters(), 1.0)
        # update self.local_module.parameters()'s gradients to shared_module
        # optimize shared_module
        self.update_shared_grads()
        # delete current buffer
        self.clear_data()
        # synchronize to current shared_module
        self.synchronize_local()


class Trainer:
    def __init__(self, env_name, worker_ID, worker : Worker, seed = 42):
        self.env_name = env_name
        self.ID = worker_ID
        self.worker = worker

        self.seed = seed + worker_ID

    def train(self, episodes : int, print_info = False):
        # NotImplemented!!! self.agent.train_mode()
        # initialize variables
        steps = 0
        reward_sum = 0
        total_reward = 0
        avg_rewards = []

        # make env
        env = gym.make(self.env_name)
        observation, info = env.reset(seed = self.seed)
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
            