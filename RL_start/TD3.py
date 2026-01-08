from collections import deque, namedtuple
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

# prototype for residual value net
# for different depths of action conditioning
class ResidualCritic(nn.Module):
    def __init__(self, statesize, actionsize):
        super().__init__()
        self.state_size = statesize
        self.action_size = actionsize

        self.layer1 = nn.Linear(statesize, 128)
        self.layer2 = nn.Linear(128, 128)

        self.Value = nn.Linear(128, 1)
        self.Advantage1 = nn.Linear(128 + actionsize, 64)
        self.Advantage2 = nn.Linear(64, 1)

    def forward(self, states : torch.Tensor, actions : torch.Tensor):
        assert states.ndim == 2 and actions.ndim == 2
        assert states.shape[1] == self.state_size
        assert len(states) == len(actions)

        output = F.leaky_relu(self.layer1(states))
        state_features = F.leaky_relu(self.layer2(output))
        # compute V
        value = self.Value(state_features)
        # compute A
        combined_features = torch.cat([state_features, actions], dim = 1)
        output = F.relu(self.Advantage1(combined_features))
        advantages = self.Advantage2(output)
        # compute Q
        Q = value + advantages - advantages.mean(dim = 1)
        return Q
    


Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))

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



class Critic(nn.Module):
    def __init__(self, statesize, actionsize):
        super().__init__()
        self.state_size = statesize
        self.action_size = actionsize

        self.layer1 = nn.Linear(statesize + actionsize, 256)
        self.layer2 = nn.Linear(256, 256)
        self.layer3 = nn.Linear(256, 1)

    def forward(self, states : torch.Tensor, actions : torch.Tensor):
        assert states.ndim == 2 and actions.ndim == 2
        assert states.shape[1] == self.state_size
        assert len(states) == len(actions)

        features = torch.cat([states, actions], dim = 1)

        output = F.leaky_relu(self.layer1(features))
        output = F.leaky_relu(self.layer2(output))
        return self.layer3(output)

class Actor(nn.Module):
    def __init__(self, statesize : int, actionsize : int):
        super().__init__()
        self.state_size = statesize
        self.action_size = actionsize

        self.layer1 = nn.Linear(statesize, 256)
        self.layer2 = nn.Linear(256, 256)
        self.layer3 = nn.Linear(256, actionsize)
        
    def forward(self, states : torch.Tensor):
        assert states.ndim == 2
        assert states.shape[1] == self.state_size

        output = F.relu(self.layer1(states))
        output = F.relu(self.layer2(output))
        # outputs value between -1 to 1
        return F.tanh(self.layer3(output))

class DDPG_Agent:
    def __init__(self, observation_space, action_space, actor_lr = 1e-4, critic_lr = 1e-4, capacity = 30000, tau = 0.005, discount = 0.99, noise_std = 0.1):
        assert isinstance(action_space, gym.spaces.box.Box)
        # info
        self.state_dim = observation_space.shape[0]
        self.action_dim = action_space.shape[0]
        # set action range
        try:
            action_low = torch.from_numpy(action_space.low).type(torch.float32)
            action_high = torch.from_numpy(action_space.high).type(torch.float32)
            self.action_scale = 0.5 * (action_high - action_low)
            self.action_loc = action_low
        except Exception as e:
            print("check env's action range")
            raise e
        # hyperparams
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.discount = discount
        self.tau = tau
        self.noise_std = noise_std

        # network
        self.actor = Actor(self.state_dim, self.action_dim)
        self.critic = Critic(self.state_dim, self.action_dim)
        # target network
        self.target_actor = Actor(self.state_dim, self.action_dim)
        self.target_critic = Critic(self.state_dim, self.action_dim)
        
        # initialize target networks
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_actor.eval()
        self.target_critic.eval()

        # memory
        self.memory = ReplayBuffer(capacity)
        # loss fn
        self.loss_fn = F.smooth_l1_loss
        # optimizer
        self.actor_optimizer = Adam(self.actor.parameters(), lr = self.actor_lr)
        self.critic_optimizer = Adam(self.critic.parameters(), lr = self.critic_lr)

        # train mode
        self.train = True

    def rescale_action(self, action : torch.Tensor):
        action = self.action_loc + self.action_scale * (action + 1)
        return action
    
    def noisy_action(self, action : torch.Tensor):
        assert action.shape == (1, self.action_dim)
        # add noise
        if self.train:
            Noise = self.noise_std * torch.randn_like(action)
        else:
            Noise = 0.0
        return action + Noise
    
    def choose_action(self, state : torch.Tensor):
        assert state.shape == (1, self.state_dim)
        with torch.no_grad():
            action = self.actor(state)
            action = self.noisy_action(action)
            action = torch.clamp(action, min = -1, max = 1)
            action = self.rescale_action(action)
            return action.squeeze(dim = 0).numpy()
        
    def make_batch(self, batch_size : int):
        samples = self.memory.sample(batch_size)
        s_lst, a_lst, r_lst, s_prime_lst, done_lst = zip(*samples)
        
        s_lst = torch.from_numpy(np.stack(s_lst)).type(torch.float32)
        a_lst = torch.from_numpy(np.stack(a_lst)).type(torch.float32)
        r_lst = torch.tensor(r_lst, dtype=torch.float32)
        not_terminated_mask = 1.0 - torch.tensor(done_lst, dtype=torch.float32)
        s_prime_lst = torch.from_numpy(np.stack(s_prime_lst)).type(torch.float32)


        assert s_lst.shape == (batch_size, self.state_dim)
        assert a_lst.shape == (batch_size, self.action_dim)
        assert r_lst.shape == (batch_size,)
        assert not_terminated_mask.shape == (batch_size,)
        assert s_prime_lst.shape == s_lst.shape

        return s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask

    def learn(self, batch_size : int):
        # UPDATE CRITIC
        self.critic_optimizer.zero_grad() 
        s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask = self.make_batch(batch_size)
       
        # critic loss
        with torch.no_grad():
            a_prime_lst = self.target_actor(s_prime_lst)
            a_prime_lst = self.rescale_action(a_prime_lst)
            s_prime_values = self.target_critic(s_prime_lst, a_prime_lst).squeeze(dim = -1) * not_terminated_mask
            target = r_lst + self.discount * s_prime_values

        estimate = self.critic(s_lst, a_lst).squeeze(dim = -1)
        critic_loss = self.loss_fn(estimate, target)
        critic_loss.backward()

        # clip gradients
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # UPDATE ACTOR
        self.actor_optimizer.zero_grad()

        # disable critic gradient
        for p in self.critic.parameters():
            p.requires_grad = False

        # actor objective
        recomputed_a_lst = self.actor(s_lst)
        rescaled_a_lst = self.rescale_action(recomputed_a_lst)
        actor_loss = - self.critic(s_lst, rescaled_a_lst).mean()
        actor_loss.backward()
    
        # clip gradients
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # re-enable critic gradient
        for p in self.critic.parameters():
            p.requires_grad = True
        
        # SOFT UPDATE    
        self.soft_transfer_knowledge()

    def soft_transfer_knowledge(self):
        for policy_param, target_param in zip(self.actor.parameters(), self.target_actor.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

        for policy_param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)
    
    def clear_memory(self):
        self.memory.clear()

    def save_transition(self, *args):
        self.memory.push(*args)

    def train_mode(self):
        self.train = True
    def eval_mode(self):
        self.train = False


class TD3_Agent(DDPG_Agent):
    def __init__(self, observation_space, action_space, actor_lr = 1e-4, critic_lr = 1e-4, capacity = 30000, tau = 0.005, discount = 0.99, noise_std = 0.1, sigma = 0.1, c = 0.3, d = 2):
        assert isinstance(action_space, gym.spaces.box.Box)
        # info
        self.state_dim = observation_space.shape[0]
        self.action_dim = action_space.shape[0]
        # set action range
        try:
            action_low = torch.from_numpy(action_space.low).type(torch.float32)
            action_high = torch.from_numpy(action_space.high).type(torch.float32)
            self.action_scale = 0.5 * (action_high - action_low)
            self.action_loc = action_low
        except Exception as e:
            print("check env's action range")
            raise e
        # hyperparams
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.discount = discount
        self.tau = tau
        self.noise_std = noise_std
        self.train_noise_sigma = sigma
        self.train_noise_clip = c
        self.delay = d

        # network
        self.actor = Actor(self.state_dim, self.action_dim)
        
        self.critic1 = Critic(self.state_dim, self.action_dim)
        self.critic2 = Critic(self.state_dim, self.action_dim)

        # target network
        self.target_actor = Actor(self.state_dim, self.action_dim)

        self.target_critic1 = Critic(self.state_dim, self.action_dim)
        self.target_critic2 = Critic(self.state_dim, self.action_dim)

        # initialize target networks
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.target_actor.eval()
        self.target_critic1.eval()
        self.target_critic2.eval()

        # memory
        self.memory = ReplayBuffer(capacity)
        # loss fn
        self.loss_fn = F.smooth_l1_loss
        # optimizer
        self.actor_optimizer = Adam(self.actor.parameters(), lr = self.actor_lr)
        self.critic1_optimizer = Adam(self.critic1.parameters(), lr = self.critic_lr)
        self.critic2_optimizer = Adam(self.critic2.parameters(), lr = self.critic_lr)

        # train mode
        self.train = True

    def smooth_action(self, action : torch.Tensor):
        train_noise = torch.randn_like(action) * self.train_noise_sigma
        clipped_train_noise = torch.clamp(train_noise, - self.train_noise_clip, self.train_noise_clip)
        action = action + clipped_train_noise
        return torch.clamp(action, -1, 1)
    
    def actor_update_needed(self):
        return (self.memory.throughput % self.delay == 0)
        
    def learn(self, batch_size : int):
        # UPDATE CRITIC
        self.critic1_optimizer.zero_grad()
        self.critic2_optimizer.zero_grad() 

        s_lst, a_lst, r_lst, s_prime_lst, not_terminated_mask = self.make_batch(batch_size)
       
        # critic loss
        with torch.no_grad():
            a_prime_lst = self.target_actor(s_prime_lst)
            a_prime_lst = self.smooth_action(a_prime_lst)
            a_prime_lst = self.rescale_action(a_prime_lst)
            target_1 = self.target_critic1(s_prime_lst, a_prime_lst).squeeze(dim = -1)
            target_2 = self.target_critic2(s_prime_lst, a_prime_lst).squeeze(dim = -1)
            critic_underestimates = torch.min(target_1, target_2)
            s_prime_values =  critic_underestimates * not_terminated_mask
            target = r_lst + self.discount * s_prime_values

        estimate_1 = self.critic1(s_lst, a_lst).squeeze(dim = -1)
        estimate_2 = self.critic2(s_lst, a_lst).squeeze(dim = -1)
        
        critic1_loss = self.loss_fn(estimate_1, target)
        critic2_loss = self.loss_fn(estimate_2, target)
        
        critic1_loss.backward()
        critic2_loss.backward()

        # clip gradients
        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), 1.0)
        self.critic1_optimizer.step()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), 1.0)
        self.critic2_optimizer.step()
        
        if self.actor_update_needed():
            # UPDATE ACTOR
            self.actor_optimizer.zero_grad()

            # disable critic gradient
            for p in self.critic1.parameters():
                p.requires_grad = False

            # actor objective
            recomputed_a_lst = self.actor(s_lst)
            rescaled_a_lst = self.rescale_action(recomputed_a_lst)
            actor_loss = - self.critic1(s_lst, rescaled_a_lst).mean()
            actor_loss.backward()
        
            # clip gradients
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()

            # re-enable critic gradient
            for p in self.critic1.parameters():
                p.requires_grad = True
            
            # (SOFT UPDATE)
            self.soft_transfer_knowledge()
    
    def soft_transfer_knowledge(self):
        for policy_param, target_param in zip(self.actor.parameters(), self.target_actor.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

        for policy_param, target_param in zip(self.critic1.parameters(), self.target_critic1.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)
        
        for policy_param, target_param in zip(self.critic2.parameters(), self.target_critic2.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

class Decayer:
    def __init__(self, start, end, steps, threshold):
        self.start_noise = start
        self.end_noise = end
        self.steps_taken = 0
        self.threshold = threshold
        self.factor_noise = (end/start)**(1/steps)
    # called at the beginning
    def init_agent(self, agent : DDPG_Agent):
        agent.noise_std = self.start_noise
    # called every learning step
    def step_agent(self, agent : DDPG_Agent):
        self.steps_taken += 1
        if (self.steps_taken > self.threshold) and (agent.noise_std > self.end_noise):
            agent.noise_std *= self.factor_noise
    def print(self, agent : DDPG_Agent):
        print(f"Noise std : {agent.noise_std}")


class Trainer:
    def __init__(self, env_name = "Pendulum-v1"):
        self.env_name = env_name
        self.agent = None
        
    def set_agent(self, agent : DDPG_Agent, decayer : Decayer):
        self.agent = agent
        self.decayer = decayer
        self.decayer.init_agent(self.agent)

    def initialize_agent(self, decayer : Decayer, actor_lr = 1e-4, critic_lr = 1e-4, capacity = 30000, tau = 0.005):
        env = gym.make(self.env_name)
        self.agent = TD3_Agent(env.observation_space, env.action_space, actor_lr, critic_lr, capacity, tau)
        self.decayer = decayer
        self.decayer.init_agent(self.agent)
        env.close()

    def train(self, episodes : int, batch_size = 50, first_lag_steps = 1000, print_info = False):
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
    
                # save next state
                next_state = observation

                # use prev_state, action, reward, next_state to train agent
                self.agent.save_transition(prev_state, action, reward, next_state, terminated)
                
                # train policy network
                if (self.agent.memory.throughput > first_lag_steps):
                    loss = self.agent.learn(batch_size)
                    self.decayer.step_agent(self.agent)
                    train_clock += 1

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
                print(f"---------10 Episodes Over---------")
                print(f"Episode   : {episode}")
                print(f"AvgReward : {avg_reward}")
                self.decayer.print(self.agent)
                print(f"Current throughput : {self.agent.memory.throughput}")
                if print_info:
                    print(f"---------Validation---------")
                    validation_reward = self.play(1, "human")
                    print(f"Reward : {validation_reward}")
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
        

trainer = Trainer(env_name="Pendulum-v1")
trainer.initialize_agent(decayer=Decayer(steps= 200 * 90, start = 0.1, end = 0.02, threshold= 200 * 130), capacity= 2 ** 13)
trainer.train(episodes= 220, batch_size=128, print_info=True)


trainer = Trainer(env_name="BipedalWalker-v3")
trainer.initialize_agent(decayer=Decayer(steps= 1000 * 200, start = 0.9, end = 0.3, threshold= 100 * 20), capacity= 2 ** 15)
trainer.train(episodes= 1000, batch_size=256, first_lag_steps= 16000, print_info=False)
trainer.play(2)