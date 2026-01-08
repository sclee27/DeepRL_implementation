import multiprocessing as mp
from multiprocessing import Process, Pool
import time
from A3C import ActorCritic, Worker, Trainer



def train_(trainer : Trainer, episodes):
    trainer.train(episodes)


if __name__ == "__main__":
    ENV = "CartPole-v1"
    state_size = 4
    action_size = 2
    shared_module = ActorCritic(state_size, action_size)
    shared_module.share_memory()
    STEPSIZE = 3e-4
    n_workers = 2
    episodes = 1000
    n_steps = 10
    trainers = [Trainer(ENV, i, Worker(shared_module, n_steps, stepsize= STEPSIZE)) for i in range(n_workers)]

    p = Process(target= train_, args = (trainers[0], episodes))
    n = Process(target= train_, args = (trainers[1], episodes))
    p.start()
    n.start()
    p.join()
    n.join()
