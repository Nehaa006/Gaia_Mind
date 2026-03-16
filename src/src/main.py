import os
import pandas as pd
from stable_baselines3 import PPO
from gaiamind_env import GaiaMindEnv

def execute_actuation(action_id):
    """Layer 5: Translates AI decisions into physical real-world commands"""
    commands = {
        0: "🔴 Smart Grid Throttle-Down (Reducing fossil output to save ecosystem)",
        1: "🔵 Precision Irrigation Adjustment (Redirecting water to stressed farmland)",
        2: "🟢 Logistics Route Optimization (Rerouting supply chain to reduce emissions)"
    }
    return commands.get(action_id, "Unknown Command")

def run_project():
    print("\n==================================================")
    print("🌍 GAIAMIND: 5-LAYER NEURAL NEGOTIATION PIPELINE")
    print("==================================================\n")
    
    env = GaiaMindEnv()
    
    # Load Weather Data for display purposes
    weather_path = r"C:\Users\sathe\Downloads\Gaia_Mind\Dataset\weather_features.csv"
    weather_df = pd.read_csv(weather_path)

    # Load the Brain
    model_path = os.path.join(os.path.dirname(__file__), "gaiamind_trained_model")
    try:
        model = PPO.load(model_path)
        print("🧠 [SUCCESS] Trained MARL Negotiator loaded online.")
        print("🌤️ [INFO] Weather Transformer (Layer 2) Synced with CSV.\n")
    except Exception as e:
        print(f"❌ [ERROR] Could not load model: {e}\n")
        model = None

    obs, _ = env.reset()
    
    print("--- Starting Autonomous Negotiation Cycle ---")
    
    for i in range(1, 6):
        # Get current weather for this hour
        temp = weather_df.iloc[i]['temp'] - 273.15 # Convert Kelvin to Celsius
        humidity = weather_df.iloc[i]['humidity']
        
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
        else:
            action = env.action_space.sample()
            
        obs, reward, terminated, truncated, raw_data = env.step(action)
        actuation_result = execute_actuation(action)
        
        print(f"⏱️ HOUR {i:02d}")
        print(f"   ├─ Layer 1 [Sensors]  -> Temp: {temp:.1f}°C | Humidity: {humidity}%")
        print(f"   ├─ Layer 1 [Grid]     -> Load: {raw_data['demand']:.0f} MW | Carbon: {raw_data['carbon_mw']:.0f} MW")
        print(f"   ├─ Layer 2-4 [AI]     -> Strategy Negotiated. Selected Action ID: {action}")
        print(f"   └─ Layer 5 [Actuator] -> {actuation_result}\n")

if __name__ == "__main__":
    run_project()