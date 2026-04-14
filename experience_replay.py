from collections import deque
import random

class replay_memory:
    def __init__(self, maxlen, seed = None):
        self.memory = deque([], maxlen= maxlen)

    def append(self, new_experience):
        self.memory.append(new_experience)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    #current length of the replay memory
    def len(self):
        return len(self.memory)