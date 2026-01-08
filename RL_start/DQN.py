from collections import deque, namedtuple
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import logging
import seaborn as sns

Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))

class Decay:
    def __init__(self, steps, start = 0.2, end = 0.01):
        self.cur_eps = start
        self.min_eps = end
    def decay(self):
        pass
    def eps(self):
        return max(self.cur_eps, self.min_eps)

class LinearDecay(Decay):
    def __init__(self, steps, start = 0.2, end = 0.01):
        super().__init__(steps, start, end)
        self.delta = (start - end)/ steps
    def decay(self):
        self.cur_eps -= self.delta

class ExponentialDecay(Decay):
    def __init__(self, steps, start = 0.2, end = 0.03):
        super().__init__(steps, start, end)
        self.factor = (end/start)**(1/steps)
    def decay(self):
        self.cur_eps *= self.factor


class ReplayBuffer:
    supports_PER = False
    def __init__(self, capacity):
        self.capacity = capacity
        self.throughput = 0
        self.buffer = deque([], maxlen=capacity)
    def push(self, *args):
        self.throughput += 1
        self.buffer.append(Transition(*args))
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    def clear(self):
        self.buffer.clear()

class Node:
    def __init__(self, total = 0.0, data = None):
        self.total = total
        self.data = data

    def __repr__(self):
        return f"sum : {self.total}     " + str(self.data)
    
class SegmentTree:
    def __init__(self, capacity : int):
        assert capacity > 0
        assert capacity & (capacity - 1) == 0
        # hyperparameters
        self.capacity = capacity

        # variables
        self.head_idx = 1
        self.throughput = 0
        self.write = capacity

        # initialize max_PER
        self.max_priority = 1.0

        # starts from idx 1 to capacity - 1, leaf : capacity + 0 ~ capacity + capacity - 1
        self.buffer = [Node() for _ in range(self.capacity * 2)]
    
    def is_leaf(self, idx):
        return (idx >= self.capacity) and (idx < len(self.buffer))
    
    def __len__(self):
        return min(self.throughput, self.capacity)
    
    def parent(self, idx):
        if idx < self.head_idx + 1:
            return None
        else:
            return idx // 2
    
    def children(self, idx):
        if self.is_leaf(idx):
            # leaf node, so has no child
            return None, None
        else:
            return 2 * idx, 2 * idx + 1

    # for leaf-node only!!
    def value_update(self, idx, value):
        assert self.is_leaf(idx)
        # update max priority, if needed
        if value > self.max_priority:
            self.max_priority = value
        # compute delta
        delta = value - self.buffer[idx].total
        while idx is not None:
            # change value
            self.buffer[idx].total += delta
            idx = self.parent(idx)

    def update_priorities(self, idx : list, new_priorities : torch.Tensor):
        for index, value in zip(idx, new_priorities):
            self.value_update(index, value)

    def push(self, *args):
        self.throughput += 1
        value = self.max_priority

        # update Node
        data = Transition(*args)

        curnode = self.buffer[self.write]
        delta = value - curnode.total
        curnode.data = data
        # update totals
        self.value_update(self.write, delta)
        # move write ptr
        self.write += 1
        if self.write >= (2 *self.capacity):
            self.write = self.capacity

    def range_search(self, cur_idx, query):
        left, right = self.children(cur_idx)
        while left and right:
            # not a leaf node, traverse down
            left_total = self.buffer[left].total
            if query < left_total:
                cur_idx = left
            else:
                cur_idx = right
                query -= left_total
            
            left, right = self.children(cur_idx)

        # at leaf node, return its idx and node
        return cur_idx, self.buffer[cur_idx]

    def sample(self, batch_size, beta):
        indexes = []
        samples = []
        priorities = []
        total = self.buffer[self.head_idx].total
        segment = total / batch_size
        for i in range(batch_size):
            query = random.uniform(i*segment, (i+1)*segment)
            idx, node = self.range_search(self.head_idx, query)
            indexes.append(idx)
            samples.append(node.data)
            priorities.append(node.total)
        # compute, normalize weights
        weights = (torch.tensor(priorities, dtype= torch.float32) / total * len(self)) ** -beta
        weights /= (weights.max() + 1e-8)
        
        # nodes will be a list of tuples (idx, Node)
        return indexes, weights.detach(), samples
    
    def print_priorities(self):
        leaf_range = np.arange(start=self.capacity, stop = self.capacity * 2)
        priorities = np.array([self.buffer[idx].total for idx in leaf_range])
        
        sns.violinplot(data = priorities)
        plt.show()



class PriorityReplayBuffer(ReplayBuffer):
    supports_PER = True
    def __init__(self, capacity, alpha = 0.6, beta = 0.4):
        self.capacity = capacity
        self.throughput = 0
        self.tree = SegmentTree(capacity)
        self.alpha = alpha
        self.beta = beta
    
    def push(self, *args):
        self.throughput += 1
        self.tree.push(*args)

    def sample(self, batch_size):
        return self.tree.sample(batch_size, self.beta)
    
    def clear(self):
        self.throughput = 0
        self.tree = SegmentTree(self.capacity)

    def update_priorities(self, indexes : list, TDEs : torch.Tensor):
        PERs = (TDEs.abs() + 1e-8) ** self.alpha
        self.tree.update_priorities(indexes, PERs)
    
    def print_priorities(self):
        self.tree.print_priorities()


class DQN(nn.Module):
    def __init__(self, statesize, actionsize):
        super().__init__()
        self.state_size = statesize
        
        self.layer1 = nn.Linear(statesize, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, actionsize)

    def forward(self, x : torch.Tensor):
        assert x.ndim == 2
        assert x.shape[1] == self.state_size
        output = F.relu(self.layer1(x))
        output = F.relu(self.layer2(output))
        return self.layer3(output)
    
class DeulingDQN(nn.Module):
    def __init__(self, statesize, actionsize):
        super().__init__()
        self.state_size = statesize
        self.layer1 = nn.Linear(statesize, 128)
        self.layer2 = nn.Linear(128, 256)
        self.layer3 = nn.Linear(256, 64)
        self.Value = nn.Linear(64, 1)
        self.Advantage = nn.Linear(64, actionsize)

    def forward(self, x : torch.Tensor):
        assert x.ndim == 2
        assert x.shape[1] == self.state_size
        output = F.relu(self.layer1(x))
        output = F.relu(self.layer2(output))
        output = F.relu(self.layer3(output))
        # value : tensor (N, 1)
        # advantage : tensor (N, action_size)
        value = self.Value(output)
        advantage = self.Advantage(output)

        Qvalues = value + advantage - advantage.mean(axis = 1, keepdim = True)
        return Qvalues




class DQN_Agent:
    def __init__(self, observation_space, action_space, lr = 1e-4, capacity = 30000, tau = 0.005, eps = 0.1, discount = 0.99):
        # info
        self.observation_space = observation_space
        self.action_space = action_space
        self.lr = lr
        self.discount = discount
        self.eps = eps
        self.tau = tau

        # network
        self.policy_network = DeulingDQN(self.observation_space.shape[0], self.action_space.n)
        self.target_network = DeulingDQN(self.observation_space.shape[0], self.action_space.n)
        # memory
        self.memory = PriorityReplayBuffer(capacity)
        # loss fn
        self.loss_fn = F.smooth_l1_loss
        # optimizer
        self.optimizer = Adam(self.policy_network.parameters(), lr = lr)

        # train mode
        self.train = True

        # initialize networks
        self.target_network.load_state_dict(self.policy_network.state_dict())
        self.target_network.eval()
        self.policy_network.train()
    
    def get_Qvalues(self, states : torch.Tensor):
        with torch.no_grad():
            return self.policy_network(states)

    def choose_action(self, state : torch.Tensor):
        if self.train:
            prob = random.random()
            if prob < self.eps:
                return self.action_space.sample()
        with torch.no_grad():
            return self.policy_network(state).max(dim = 1).indices.item()
        
    def make_batch(self, batch_size : int):
        if self.memory.supports_PER:
            indexes, weights, samples = self.memory.sample(batch_size)
        else:
            samples = self.memory.sample(batch_size)
        s_lst, a_lst, r_lst, s_prime_lst, done_lst = zip(*samples)
        
        s_lst = torch.from_numpy(np.stack(s_lst)).type(torch.float32)
        a_lst = torch.tensor(a_lst, dtype=torch.int32)
        r_lst = torch.tensor(r_lst, dtype=torch.float32)
        # s_prime_lst = [nparray(1,2,3,4), None, (2, 3, 4,1), None, ...]
        not_terminated_mask = 1.0 - torch.tensor(done_lst, dtype=torch.float32)
        s_prime_lst = torch.from_numpy(np.stack(s_prime_lst)).type(torch.float32)


        assert s_lst.shape == (batch_size, self.observation_space.shape[0])
        assert a_lst.shape == (batch_size,)
        assert r_lst.shape == (batch_size,)
        assert not_terminated_mask.shape == (batch_size,)
        assert s_prime_lst.shape == s_lst.shape

        if self.memory.supports_PER:
            assert weights.shape == (batch_size,)
            return indexes, weights, (s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask)
        
        else:
            return s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask

    def learn(self, batch_size : int):
        if self.memory.supports_PER:
            indexes, weights, values = self.make_batch(batch_size)
            s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask = values
        else:
            s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask = self.make_batch(batch_size)

        with torch.no_grad():
            s_prime_values = self.target_network(s_prime_lst).max(dim = 1).values * not_terminated_mask
            target = r_lst + self.discount * s_prime_values

        estimate = self.policy_network(s_lst).gather(1, a_lst.unsqueeze(dim = 1)).squeeze()

        if self.memory.supports_PER:
            loss = (self.loss_fn(estimate, target, reduction= "none") * weights).mean()
        else:
            loss = self.loss_fn(estimate, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), 1.0)
        self.optimizer.step()

        # compute PER, if needed
        if self.memory.supports_PER:
            with torch.no_grad():
                tde = (target - estimate)
                self.memory.update_priorities(indexes, tde)
        return loss.detach()
    
    def hard_transfer_knowledge(self):
        self.target_network.load_state_dict(self.policy_network.state_dict())

    def soft_transfer_knowledge(self):
        for policy_param, target_param in zip(self.policy_network.parameters(), self.target_network.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

    def clear_memory(self):
        self.memory.clear()

    def save_transition(self, *args):
        self.memory.push(*args)

    def train_mode(self):
        self.train = True
    def eval_mode(self):
        self.train = False


class DoubleDQN_Agent(DQN_Agent):
    def learn(self, batch_size):
        if self.memory.supports_PER:
            indexes, weights, values = self.make_batch(batch_size)
            s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask = values
        else:
            s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask = self.make_batch(batch_size)

        with torch.no_grad():
            s_prime_actions = self.policy_network(s_prime_lst).max(dim = 1).indices
            s_prime_values = self.target_network(s_prime_lst).gather(1, s_prime_actions.unsqueeze(dim = 1)).squeeze() * not_terminated_mask
            target = r_lst + self.discount * s_prime_values

        estimate = self.policy_network(s_lst).gather(1, a_lst.unsqueeze(dim = 1)).squeeze()

        if self.memory.supports_PER:
            loss = (self.loss_fn(estimate, target, reduction= "none") * weights).mean()
        else:
            loss = self.loss_fn(estimate, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), 1.0)
        self.optimizer.step()

        # compute PER, if needed
        if self.memory.supports_PER:
            with torch.no_grad():
                tde = (target - estimate)
                self.memory.update_priorities(indexes, tde)
        return loss.detach()


'''
Logger implementation!
Does not work well, and API only integrated with ReplayBuffer
PriorityReplayBuffer will run, but soon will raise Exception
'''

class Logger:
    def __init__(self, buffer : ReplayBuffer, decrease_rate):
        self.buffer = buffer
        self.records = {}
        self.decrease_rate = decrease_rate
        self.prev_reward = 0

    def scrap_data(self, steps):
        episode_data = []
        for i in range(-steps, 0):
            episode_data.append(self.buffer.buffer[i])
        return episode_data

    def criteria(self, current_reward):
        if (current_reward / (self.prev_reward + 1e-3)) < 0.5:
            return True
        else:
            return False
        
    def criteria(self, current_reward):
        return False

    def log(self, agent : DQN_Agent, episode : int, steps : int, current_reward):
        if self.criteria(current_reward):
            record = self.scrap_data(steps)
        
            states, _, _, _, _ = agent.make_batch(1000)
            Qvalues = agent.get_Qvalues(states)
            probs = F.softmax(Qvalues, dim=1)
            entropy = -(probs * probs.log()).sum(dim=1).mean()


            explanation = f"Episode : {episode}     Previous : {self.prev_reward}    Current : {current_reward}"

            Q_statistics = f"QMean : {Qvalues.mean()}    QStd : {Qvalues.std()}   QMax : {Qvalues.max()}"

            Entropy = f"Entropy : {entropy}"
            

            self.records[episode] = (record, explanation, Q_statistics, Entropy)
        self.prev_reward = current_reward
    def print_log(self):
        for key, value in self.records.items():
            data, explanation, q, e = value
            print(explanation)
            print(q)
            print(e)
            print("")

    def replay(self):
        env = gym.make("CartPole-v1", render_mode="human")
        for key, value in self.records.items():
            data, explanation, q, e = value
            print(explanation)
            print(q)
            print(e)
            env.reset()
            env.unwrapped.state = data[0].state.copy()
            for transition in data:
                observation, reward, terminated, truncated, info = env.step(transition.action)
                print(observation == transition.next_state)
        env.close()



class Trainer:
    def __init__(self, env_name = "CartPole-v1"):
        self.env_name = env_name
        self.agent = None
        
    def set_agent(self, agent : DQN_Agent, eps_decayer : Decay):
        self.agent = agent
        self.eps_decayer = eps_decayer
        self.agent.eps = self.eps_decayer.eps()
        self.logger = Logger(self.agent.memory, 0.5)


    def initialize_agent(self, eps_decayer : Decay, lr = 5e-4, capacity = 10000, tau = 0.005, eps = 0.1):
        env = gym.make(self.env_name)
        self.eps_decayer = eps_decayer
        self.agent = DoubleDQN_Agent(env.observation_space, env.action_space, lr, capacity, tau, self.eps_decayer.eps())
        self.logger = Logger(self.agent.memory, 0.5)
        env.close()

    def train(self, episodes : int, batch_size = 50, update_per_step = 100, first_lag_steps = 1000, print_info = False):
        self.agent.train_mode()
        # initialize variables
        train_clock = 0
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
                action = self.agent.choose_action(torch.from_numpy(prev_state).type(torch.float32).unsqueeze(dim = 0))
                # env step
                observation, reward, terminated, truncated, info = env.step(action)
                # update step variable
                total_reward += reward
                steps += 1
    
                done = terminated or truncated
                # save next state
                next_state = observation

                # use prev_state, action, reward, next_state to train agent
                self.agent.save_transition(prev_state, action, reward, next_state, done)
                
                # train policy network
                if self.agent.memory.throughput > first_lag_steps:
                    loss = self.agent.learn(batch_size)
                    self.eps_decayer.decay()
                    self.agent.eps = self.eps_decayer.eps()
                    # (SOFT UPDATE)
                    self.agent.soft_transfer_knowledge()
                    train_clock += 1

                # perform lagged update (HARD UPDATE)
                #if (train_clock + 1) % update_per_step == 0:
                #    train_clock = 0
                #    self.agent.transfer_knowledge()

            observation, info = env.reset()
            # save variables
            reward_sum += total_reward
            if self.agent.memory.throughput > 1000:
                self.logger.log(self.agent, episode, steps, total_reward)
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
                print(f"Epsilon   : {self.eps_decayer.eps()}")
                print(f"Current throughput : {self.agent.memory.throughput}")

                print(f"---------Validation---------")
                validation_reward = self.play(10, None)
                print(f"Reward : {validation_reward}")
                print(f"----------------------------")
                reward_sum = 0
                # show priority distribution
                if print_info:
                    self.agent.memory.print_priorities()


        env.close()
        plt.plot(avg_rewards)
        plt.show()
    
    def play(self, episodes : int, mode = "human"):
        # initialize variables
        steps = 0
        reward_sum = 0
        total_reward = 0
        self.agent.eval_mode()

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
                action = self.agent.choose_action(torch.from_numpy(prev_state).type(torch.float32).unsqueeze(dim = 0))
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
        self.agent.train_mode()
        avg_reward = reward_sum / episodes
        print(f"Avg Reward : {avg_reward}")
        return avg_reward
        

trainer = Trainer()
trainer.initialize_agent(eps_decayer=ExponentialDecay(steps= 30000, start = 1.0, end = 0.1), lr = 1e-4, capacity= 2 ** 13, tau = 0.005, eps = 0.1)
# only for cartpole
trainer.train(200)
trainer.play(5)