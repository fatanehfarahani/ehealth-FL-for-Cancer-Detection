import flwr as fl
import numpy as np
import pandas as pd
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
from sklearn.model_selection import train_test_split
from rl_agent import RLAgent
from sksurv.metrics import concordance_index_censored
import base64


# Helper functions for serialization
def serialize_q_table(q_table):
    return base64.b64encode(q_table.tobytes()).decode('utf-8')


def deserialize_q_table(q_table_str):
    q_table_bytes = base64.b64decode(q_table_str.encode('utf-8'))
    array = np.frombuffer(q_table_bytes, dtype=np.float64)
    n_states = 12  # This should match the client's n_states
    n_actions = array.size // n_states
    return array.reshape((n_states, n_actions))


# Load and preprocess METABRIC data
def load_data():
    data = pd.read_csv('BreastCancerMETABRIC.csv')
    data['event'] = data['event'].astype(bool)
    X = data.drop(['time', 'event'], axis=1)
    y = Surv.from_dataframe('event', 'time', data)
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)
    return (X_train, y_train), (X_valid, y_valid)


# Define Flower client
class RLClient(fl.client.NumPyClient):
    def __init__(self, agent, train_data, valid_data):
        self.agent = agent
        self.train_data = train_data
        self.valid_data = valid_data
        self.model = CoxPHSurvivalAnalysis()
        self.round = 0

    def get_parameters(self, config=None):
        return [serialize_q_table(self.agent.q_table)]

    def set_parameters(self, parameters):
        self.agent.q_table = deserialize_q_table(parameters[0])

    def fit(self, parameters, config):
        self.round += 1
        self.set_parameters(parameters)
        X_train, y_train = self.train_data
        X_valid, y_valid = self.valid_data

        # Train the model
        self.model.fit(X_train, y_train)

        # Train RL agent
        initial_score = self.compute_c_index(X_valid, y_valid)
        for _ in range(100):
            state = self.agent.get_state(np.random.rand(X_train.shape[1]))
            action = self.agent.choose_action(state)
            # Cox PH model does not have max_features, so we skip this step
            self.model.fit(X_train, y_train)
            new_score = self.compute_c_index(X_valid, y_valid)
            reward = new_score - initial_score
            next_state = self.agent.get_state(np.random.rand(X_train.shape[1]))
            self.agent.learn(state, action, reward, next_state)
            initial_score = new_score

        final_score = self.compute_c_index(X_valid, y_valid)
        return self.get_parameters(), len(X_train), {"score": float(final_score)}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        X_valid, y_valid = self.valid_data
        score = self.compute_c_index(X_valid, y_valid)
        return float(score), len(X_valid), {"score": float(score)}

    def compute_c_index(self, X, y):
        prediction = self.model.predict(X)
        return concordance_index_censored(y['event'], y['time'], prediction)[0]


# Load data and initialize environment and agent
train_data, valid_data = load_data()
n_states = 12
n_actions = 8
agent = RLAgent(n_states=n_states, n_actions=n_actions)
client = RLClient(agent, train_data, valid_data)


# Start Flower client
def main():
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)


if __name__ == "__main__":
    main()
