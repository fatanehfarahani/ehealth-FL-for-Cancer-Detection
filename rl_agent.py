import numpy as np

class RLAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.6, epsilon=0.1):
        self.n_states = n_states
        self.n_actions = n_actions
        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_state(self, features):
        return np.digitize(features.mean(), bins=np.linspace(0, 1, self.n_states))

    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            action = np.random.choice(range(self.n_actions))
        else:
            action = np.argmax(self.q_table[state])
        return action

    def learn(self, state, action, reward, next_state):
        predict = self.q_table[state, action]
        target = reward + self.gamma * np.max(self.q_table[next_state])
        self.q_table[state, action] = (1 - self.alpha) * predict + self.alpha * target
