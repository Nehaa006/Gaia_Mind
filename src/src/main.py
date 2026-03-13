import os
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
    
    # LOAD THE TRAINED BRAIN!
    model_path = os.path.join(os.path.dirname(__file__), "gaiamind_trained_model")
    try:
        model = PPO.load(model_path)
        print("🧠 [SUCCESS] Trained MARL Negotiator loaded online.\n")
    except Exception as e:
        print(f"❌ [ERROR] Could not load trained model. Using random fallbacks. {e}\n")
        model = None

    obs, _ = env.reset()
    
    print("--- Starting Autonomous Negotiation Cycle ---")
    
    for i in range(1, 6): # Run 5 simulation hours
        
        # If we have the trained brain, use it to predict the best action!
        if model is not None:
            action, _states = model.predict(obs, deterministic=True)
            action = int(action) # Convert from numpy format to standard integer
        else:
            action = env.action_space.sample() # Fallback if model is missing
            
        obs, reward, terminated, truncated, raw_data = env.step(action)
        
        actuation_result = execute_actuation(action)
        
        print(f"⏱️ HOUR {i:02d}")
        print(f"   ├─ Layer 1 [Sensors]  -> Grid Load: {raw_data['demand']:.0f} MW | Carbon Output: {raw_data['carbon_mw']:.0f} MW")
        print(f"   ├─ Layer 2-4 [AI]     -> Graph State Negotiated. Selected Action ID: {action}")
        print(f"   └─ Layer 5 [Actuator] -> {actuation_result}\n")
        
        if terminated or truncated:
            break

if __name__ == "__main__":
    run_project()