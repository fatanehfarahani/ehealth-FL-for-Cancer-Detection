import flwr as fl
from flwr.server.strategy import FedAvg
import numpy as np
import io
from rl_agent import RLAgent
import base64
import pickle

# Helper functions for serialization
def serialize_q_table(q_table):
    return base64.b64encode(q_table.tobytes()).decode('utf-8')

def deserialize_q_table(q_table_str):
    q_table_bytes = base64.b64decode(q_table_str.encode('utf-8'))
    array = np.frombuffer(q_table_bytes, dtype=np.float64)
    n_states = 12  # This should match the client's n_states
    n_actions = array.size // n_states
    return array.reshape((n_states, n_actions))




# Define custom Flower server
class FedServer(fl.server.Server):
    def __init__(self, rl_agent, n_states, n_actions, client_manager):
        super().__init__(client_manager=client_manager)
        self.rl_agent = rl_agent
        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)

    def get_parameters(self):
        return fl.common.Parameters(tensors=[self.q_table.tobytes()], tensor_type="bytes")

    def set_parameters(self, parameters):
        array = np.frombuffer(parameters.tensors[0], dtype=np.float64)
        n_actions = array.size // self.q_table.shape[0]
        self.q_table = array.reshape((self.q_table.shape[0], n_actions))

# Define the custom FedAvg strategy

class CustomStrategy(FedAvg):
    def aggregate_fit(self, server_round, results, failures):
        print(f"Server: aggregate_fit called for round {server_round}")
        print(f"Server: Number of results: {len(results)}")
        aggregated_q_tables = []

        for idx, (client_proxy, fit_res) in enumerate(results):
            print(f"Server: Processing result from client {idx}")
            try:
                q_table_array = np.frombuffer(fit_res.parameters.tensors[0], dtype=np.float64)
                n_states = 12  # This should match the client's n_states
                n_actions = 8  # This should match the client's n_actions
                q_table = q_table_array.reshape((n_states, n_actions))
                print(f"Server: Received Q-table shape from client {idx}: {q_table.shape}, dtype: {q_table.dtype}")
                aggregated_q_tables.append(q_table)
            except Exception as e:
                print(f"Server: Error processing Q-table from client {idx}: {e}")
                print(f"Server: Q-table array size: {q_table_array.size}")

        if not aggregated_q_tables:
            print("Server: No valid Q-tables received from clients")
            return None, {}

        # Stack all Q-tables and compute the mean
        aggregated_q_table = np.mean(np.stack(aggregated_q_tables, axis=0), axis=0)

        print(f"Server: Aggregated Q-table shape: {aggregated_q_table.shape}, dtype: {aggregated_q_table.dtype}")

        # Convert the aggregated Q-table back to bytes
        aggregated_q_table_bytes = aggregated_q_table.tobytes()

        return fl.common.Parameters(tensors=[aggregated_q_table_bytes], tensor_type="bytes"), {}

    def aggregate_evaluate(self, server_round, results, failures):
        print(f"Server: aggregate_evaluate called for round {server_round}")
        print(f"Server: Number of results: {len(results)}, Number of failures: {len(failures)}")

        if not results:
            print("Server: No results received")
            return None, {}
        # Extract the scores from the results
        scores = [fit_res.metrics["score"] for _, fit_res in results]
        print(f"Server: Received scores: {scores}")
        # Use the max function to aggregate the scores
        max_score = max(scores)
        return float(max_score), {}

# Initialize RL agent
rl_agent = RLAgent(n_states=12, n_actions=8)  # 8 actions for 8 max_features options

# Create a ClientManager instance
client_manager = fl.server.SimpleClientManager()

# Create the FedServer instance with the ClientManager
server = FedServer(rl_agent, n_states=12, n_actions=8, client_manager=client_manager)

# Create the CustomStrategy
strategy = CustomStrategy(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=2,
    min_evaluate_clients=2,
    min_available_clients=2,
)

# Create the ServerConfig with num_rounds
server_config = fl.server.ServerConfig(num_rounds=8)

# Start the Flower server with the ServerConfig
fl.server.start_server(server_address="[::]:8080", config=server_config, strategy=strategy)
