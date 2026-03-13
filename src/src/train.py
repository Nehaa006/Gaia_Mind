import os
from stable_baselines3 import PPO
from gaiamind_env import GaiaMindEnv

def train_agent():
    print("==================================================")
    print("🧠 INITIATING GAIAMIND MARL TRAINING SEQUENCE")
    print("==================================================\n")
    
    # 1. Load the Environment (which connects to your Kaggle data)
    env = GaiaMindEnv()
    
    # 2. Initialize the PPO AI Algorithm
    # "MlpPolicy" tells it to use a standard neural network for the brain
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003)
    
    # 3. Train the AI! 
    # (10,000 steps is a quick prototype run. In production, this would be 1,000,000+)
    print("\nTraining the AI... (This might take a minute depending on your CPU)\n")
    model.learn(total_timesteps=10000)
    
    # 4. Save the trained "Brain" to a file
    model_path = os.path.join(os.path.dirname(__file__), "gaiamind_trained_model")
    model.save(model_path)
    
    print(f"\n✅ Training Complete! Model saved successfully as: {model_path}.zip")

if __name__ == "__main__":
    train_agent()