import flwr as fl
import numpy as np
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sklearn.model_selection import train_test_split
from sklearn.base import clone
from rl_agent import RLAgent
from sksurv.metrics import concordance_index_censored
import base64


# Helper functions for serialization
def serialize_q_table(q_table):
    return base64.b64encode(q_table.tobytes()).decode('utf-8')

def deserialize_q_table(q_table_str):
    q_table_bytes = base64.b64decode(q_table_str.encode('utf-8'))
    array = np.frombuffer(q_table_bytes, dtype=np.float64)
    n_states = 10  # This should match the client's n_states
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


# Compute gradients of the loss function with respect to the model parameters
def compute_gradients(model, X_train, y_train, X_valid, y_valid):
    baseline_score = concordance_index_censored(y_valid['event'], y_valid['time'], model.predict(X_valid))[0]
    gradients = []
    epsilon = 1e-5
    for feature_name in X_train.columns:
        X_train_perturbed = X_train.copy()
        X_train_perturbed[feature_name] += epsilon
        perturbed_model = clone(model)
        perturbed_model.max_features = 'sqrt'
        perturbed_model.fit(X_train_perturbed, y_train)
        perturbed_score = \
        concordance_index_censored(y_valid['event'], y_valid['time'], perturbed_model.predict(X_valid))[0]
        gradient = (perturbed_score - baseline_score) / epsilon
        gradients.append(gradient)
    return np.array(gradients)

# Define Flower client
class RLClient(fl.client.NumPyClient):
    def __init__(self, agent, train_data, valid_data):
        self.agent = agent
        self.train_data = train_data
        self.valid_data = valid_data
        self.model = RandomSurvivalForest(n_estimators=500, min_samples_split=20, min_samples_leaf=20, n_jobs=-1, random_state=42, max_features='sqrt')
        self.round = 0
        self.max_features_options = ['sqrt', 'log2', 0.1, 0.3, 0.5, 0.7, 0.9, None]


        # Ensure that the number of actions in the RL agent matches the number of max_features options
        if self.agent.n_actions != len(self.max_features_options):
            print(
                f"Warning: Number of actions ({self.agent.n_actions}) does not match number of max_features options ({len(self.max_features_options)})")
            self.agent.n_actions = len(self.max_features_options)
            self.agent.q_table = np.zeros((self.agent.n_states, self.agent.n_actions), dtype=np.float64)

    def get_parameters(self, config=None):
        print(f"Client: get_parameters called")
        print(f"Client Q-table shape: {self.agent.q_table.shape}, dtype: {self.agent.q_table.dtype}")
        return [self.agent.q_table.tobytes()]

    def set_parameters(self, parameters):
        print(f"Client: set_parameters called")
        q_table_array = np.frombuffer(parameters[0], dtype=np.float64)
        print(f"Received Q-table size: {q_table_array.size}")

        # Determine the shape based on the size of the array
        n_states = self.agent.n_states
        n_actions = q_table_array.size // n_states

        try:
            self.agent.q_table = q_table_array.reshape((n_states, n_actions))
            self.agent.n_actions = n_actions  # Update the number of actions
            print(f"Client: Updated Q-table shape: {self.agent.q_table.shape}, dtype: {self.agent.q_table.dtype}")
        except ValueError as e:
            print(f"Error reshaping Q-table: {e}")
            print(f"Received Q-table size: {q_table_array.size}, Expected shape: ({n_states}, {n_actions})")
            # If reshaping fails, initialize a new Q-table with the correct shape
            self.agent.q_table = np.zeros((n_states, len(self.max_features_options)), dtype=np.float64)
            self.agent.n_actions = len(self.max_features_options)

    def fit(self, parameters, config):
        print(f"Client: fit called")
        self.round += 1
        self.set_parameters(parameters)

        X_train, y_train = self.train_data
        X_valid, y_valid = self.valid_data

        # Train the model
        self.model.fit(X_train, y_train)

        # Train RL agent
        initial_score = self.compute_c_index(X_valid, y_valid)
        for _ in range(100):
            state = self.agent.get_state(np.random.rand(X_train.shape[1]))  # Random state for now
            action = self.agent.choose_action(state)

            # Apply action (modify max_features)
            self.model.max_features = self.max_features_options[action]
            self.model.fit(X_train, y_train)

            new_score = self.compute_c_index(X_valid, y_valid)
            reward = new_score - initial_score
            next_state = self.agent.get_state(np.random.rand(X_train.shape[1]))  # Random state for now

            self.agent.learn(state, action, reward, next_state)

            initial_score = new_score

        final_score = self.compute_c_index(X_valid, y_valid)

        print(f"Client: Round {self.round} - Final score: {final_score}")
        print(
            f"Client: Q-table summary: min={self.agent.q_table.min()}, max={self.agent.q_table.max()}, mean={self.agent.q_table.mean()}")
        print(f"Client: Final max_features value: {self.model.max_features}")

        return self.get_parameters(), len(X_train), {"score": float(final_score)}

    def evaluate(self, parameters, config):
        print(f"Client: evaluate called")
        self.set_parameters(parameters)
        X_valid, y_valid = self.valid_data
        score = self.compute_c_index(X_valid, y_valid)
        print(f"Client: Evaluation score: {score}")
        return float(score), len(X_valid), {"score": float(score)}

    def compute_c_index(self, X, y):
        prediction = self.model.predict(X)
        return concordance_index_censored(y['event'], y['time'], prediction)[0]

# Load data and initialize environment and agent
train_data, valid_data = load_data()



# Start Flower client
def main():
    n_states = 10
    n_actions = 8  # This should match the number of max_features_options
    agent = RLAgent(n_states=n_states, n_actions=n_actions)
    client = RLClient(agent, train_data, valid_data)
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)


if __name__ == "__main__":
    main()
