import flwr as fl
import numpy as np
import pandas as pd
from sksurv.util import Surv
from sklearn.model_selection import train_test_split
from sklearn.base import clone
from rl_agent import RLAgent
from sksurv.metrics import concordance_index_censored
import base64
import torch
import torchtuples as tt
from pycox.models import DeepHitSingle
from pycox.preprocessing.label_transforms import LabTransDiscreteTime
from pycox.evaluation import EvalSurv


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
        self.model, self.labtrans = self.initialize_deephit_model()
        self.round = 0
        self.max_features_options = ['sqrt', 'log2', 0.1, 0.3, 0.5, 0.7, 0.9, None]

        # Ensure that the number of actions in the RL agent matches the number of max_features options
        if self.agent.n_actions != len(self.max_features_options):
            print(
                f"Warning: Number of actions ({self.agent.n_actions}) does not match number of max_features options ({len(self.max_features_options)})")
            self.agent.n_actions = len(self.max_features_options)
            self.agent.q_table = np.zeros((self.agent.n_states, self.agent.n_actions), dtype=np.float64)

    def initialize_deephit_model(self):
        # Extract event and duration from y_train
        y_train = self.train_data[1]
        durations = y_train['time']
        events = y_train['event']

        # Determine the number of unique durations (time points)
        num_durations = len(np.unique(durations))

        labtrans = LabTransDiscreteTime(num_durations)

        # Fit the labtrans object with the training data
        labtrans.fit(durations, events)

        in_features = self.train_data[0].shape[1]
        num_nodes = [64, 64]
        out_features = labtrans.out_features
        net = torch.nn.Sequential(
            torch.nn.Linear(in_features, num_nodes[0]),
            torch.nn.ReLU(),
            torch.nn.Linear(num_nodes[0], num_nodes[1]),
            torch.nn.ReLU(),
            torch.nn.Linear(num_nodes[1], out_features)
        )
        model = DeepHitSingle(net, tt.optim.Adam, duration_index=labtrans.cuts)
        return model, labtrans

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

        print(f"X_train type: {type(X_train)}, y_train type: {type(y_train)}")
        print(f"y_train dtype: {y_train.dtype}")

        # Convert data to tensors
        X_train_tensor = torch.tensor(X_train.values if hasattr(X_train, 'values') else X_train, dtype=torch.float32)

        # Extract durations and events from y_train
        durations_train = y_train['time']
        events_train = y_train['event']

        # Transform the targets
        y_train_transformed = self.labtrans.transform(durations_train, events_train)

        # Convert transformed targets to tensors
        durations_train_tensor = torch.tensor(y_train_transformed[0], dtype=torch.long)
        events_train_tensor = torch.tensor(y_train_transformed[1], dtype=torch.float32)

        # Train the model
        self.model.fit((X_train_tensor, (durations_train_tensor, events_train_tensor)), batch_size=256, epochs=10,
                       verbose=True)

        # Train RL agent
        initial_score = self.compute_c_index(X_valid, y_valid)
        for _ in range(100):
            state = self.agent.get_state(np.random.rand(X_train.shape[1]))  # Random state for now
            action = self.agent.choose_action(state)

            # Apply action (modify max_features)
            self.model.max_features = self.max_features_options[action]
            self.model.fit((X_train_tensor, (durations_train_tensor, events_train_tensor)), batch_size=256, epochs=10,
                           verbose=True)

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
        X_tensor = torch.tensor(X.values if hasattr(X, 'values') else X, dtype=torch.float32)

        # Get the predicted cumulative hazard
        surv = self.model.predict_surv_df(X_tensor)

        # Use the cumulative hazard at the last time point as the risk score
        prediction = 1 - surv.iloc[-1].values

        return concordance_index_censored(y['event'], y['time'], prediction)[0]


# Load data and initialize environment and agent
train_data, valid_data = load_data()


# Start Flower client
def main():
    n_states = 10
    n_actions = 8  # This should match the number of max_features options
    agent = RLAgent(n_states=n_states, n_actions=n_actions)
    client = RLClient(agent, train_data, valid_data)
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)


if __name__ == "__main__":
    main()
