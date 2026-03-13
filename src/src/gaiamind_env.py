import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import warnings
warnings.filterwarnings("ignore")

# --- SOTA NEURAL NETWORK MOCKS (LAYERS 2, 3, 4) ---

class VisionTransformerMock(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(256, 64) 
    def forward(self, img_tensor):
        return torch.relu(self.encoder(img_tensor))

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=64, num_heads=4)
        self.fc = nn.Linear(input_dim, 64)
    def forward(self, time_series_data):
        x = self.fc(time_series_data).unsqueeze(0) 
        attn_output, _ = self.attention(x, x, x)
        return attn_output.squeeze(0)

class GraphNeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph_convolution = nn.Linear(128, 64) 
    def forward(self, vision_features, forecast_features):
        combined = torch.cat((vision_features, forecast_features), dim=-1)
        return torch.relu(self.graph_convolution(combined))

class MARLEquilibriumFinder(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3), # 3 Possible Actions
            nn.Softmax(dim=-1)
        )
    def forward(self, graph_state):
        return torch.argmax(self.actor(graph_state), dim=-1).item()

# --- THE ENVIRONMENT ENGINE ---

class GaiaMindEnv(gym.Env):
    def __init__(self):
        super(GaiaMindEnv, self).__init__()
        
        # 1. Dynamic Path Finder (Finds the 'Dataset' folder automatically)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = current_dir
        while not os.path.exists(os.path.join(project_root, 'Dataset')) and len(project_root) > 5:
            project_root = os.path.dirname(project_root)
        
        self.csv_path = os.path.join(project_root, 'Dataset', 'energy_dataset.csv')
        print(f"Loading GaiaMind Dataset from: {self.csv_path}")
        
        try:
            self.df = pd.read_csv(self.csv_path)
            self.df.fillna(method='ffill', inplace=True)
            self.has_data = True
            print("✅ Dataset loaded successfully!")
        except FileNotFoundError:
            print("❌ Dataset not found! Please check your folder names.")
            self.has_data = False

        # Initialize the AI Models
        self.vit = VisionTransformerMock()
        self.transformer = TimeSeriesTransformer(input_dim=3)
        self.gnn = GraphNeuralNetwork()
        self.marl = MARLEquilibriumFinder()

        self.max_steps = 100
        self.current_step = 0
        self.current_row = 0
        
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=0, high=1, shape=(3,), dtype=np.float32)

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0
        if self.has_data:
            self.current_row = np.random.randint(0, len(self.df) - self.max_steps)
        return self._get_state(), {}

    def _get_state(self):
        if self.has_data:
            row = self.df.iloc[self.current_row]
            # Normalize inputs from the Kaggle dataset
            grid_demand = min(row.get('total load actual', 20000) / 40000.0, 1.0) 
            solar_avail = min(row.get('generation solar', 1000) / 5000.0, 1.0)
            fossil_gen = row.get('generation fossil gas', 0) + row.get('generation fossil hard coal', 0)
            carbon_level = min(fossil_gen / 15000.0, 1.0)
            
            self.raw_data = {"demand": row.get('total load actual', 20000), "carbon_mw": fossil_gen}
        else:
            grid_demand, solar_avail, carbon_level = np.random.rand(3)
            self.raw_data = {"demand": 25000, "carbon_mw": 5000}
            
        self.state = np.array([grid_demand, solar_avail, carbon_level], dtype=np.float32)
        return self.state

    def step(self, action):
        self.current_step += 1
        if self.has_data:
            self.current_row += 1 
            
        self._get_state()
        grid_demand, solar_avail, carbon_level = self.state
        
        # Create Tensors for the Neural Networks (Layers 2 & 3)
        ts_tensor = torch.tensor(self.state, dtype=torch.float32)
        img_tensor = torch.rand(256) # Mocking the satellite feed
        
        # Push data through the SOTA pipeline to update the graph
        v_features = self.vit(img_tensor)
        t_features = self.transformer(ts_tensor)
        graph_state = self.gnn(v_features, t_features)
        
        # --- REWARD SYSTEM (How the AI learns right from wrong) ---
        reward = 0
        if action == 0: 
            reward += 1 
            reward -= 2 * carbon_level # Penalty for high carbon
        elif action == 1: 
            carbon_level -= 0.2 
            grid_demand -= 0.15 
            reward += 2 # Nature is happy
            if grid_demand < 0.2: 
                reward -= 5 # Massive penalty for blackout
        elif action == 2: 
            grid_demand -= 0.05
            carbon_level -= 0.05
            reward += 1 # Balanced compromise
            
        self.state = np.clip([grid_demand, solar_avail, carbon_level], 0, 1)
        
        # Check if the simulation should end
        terminated = bool(self.state[2] >= 1.0) # Ends if carbon crosses the red line
        truncated = bool(self.current_step >= self.max_steps) # Ends if max hours reached
        
        # Stable-Baselines3 requires exactly 5 outputs
        return self.state, float(reward), terminated, truncated, self.raw_data
        
        # Create Tensors for the Neural Networks
        ts_tensor = torch.tensor(self.state, dtype=torch.float32)
        img_tensor = torch.rand(256) 
        
        # Push data through the SOTA pipeline (Layers 2, 3, 4)
        v_features = self.vit(img_tensor)
        t_features = self.transformer(ts_tensor)
        graph_state = self.gnn(v_features, t_features)
        
        # MARL Agent negotiates the best action
        action = self.marl(graph_state)
        
        return self.state, action, self.raw_data