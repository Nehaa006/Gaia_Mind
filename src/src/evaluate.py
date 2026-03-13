#"System Stability Accuracy" metric. 
# We will test the trained AI 100 times and see how often it successfully balances the grid without triggering a blackout or crossing the carbon red-line.
#In RL, we don't measure "Accuracy"; we measure the "Success Rate" or "Cumulative Reward."


from stable_baselines3 import PPO
from gaiamind_env import GaiaMindEnv
import os

def evaluate_model(episodes=100):
    print("==================================================")
    print("📊 EVALUATING GAIAMIND 'SYSTEM STABILITY' ACCURACY")
    print("==================================================\n")
    
    env = GaiaMindEnv()
    
    # Load the trained model
    model_path = os.path.join(os.path.dirname(__file__), "gaiamind_trained_model")
    try:
        model = PPO.load(model_path)
        print("Trained model loaded successfully!\n")
    except:
        print("❌ Could not find the trained model. Did you run train.py first?")
        return

    successful_episodes = 0
    total_rewards = []

    print(f"Testing the AI over {episodes} operational cycles...\n")

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            # The AI uses its trained brain to predict the best action
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)
        
        # In our env, if it hits max_steps (100) without terminating early, it "survived"
        if env.current_step >= env.max_steps:
            successful_episodes += 1

    # Calculate the final "Accuracy" metric
    success_rate = (successful_episodes / episodes) * 100
    avg_reward = sum(total_rewards) / episodes

    print("==================================================")
    print("🎯 FINAL EVALUATION RESULTS")
    print("==================================================")
    print(f"Total Test Cycles:       {episodes}")
    print(f"Average AI Reward:       {avg_reward:.2f}")
    print(f"System Stability Score:  {success_rate:.1f}%")
    print("==================================================")
    
    if success_rate > 80:
        print("💡 The AI is highly accurate at maintaining ecological/industrial balance!")
    else:
        print("⚠️ The AI needs more training steps in train.py to improve accuracy.")

if __name__ == "__main__":
    evaluate_model()