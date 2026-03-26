import numpy as np
from src.env import VerificationEnv
from src.agent import DQNAgent

def train_agent(episodes=2000):
    env = VerificationEnv()
    agent = DQNAgent(state_size=6, action_size=3)
    
    print("Starting Training...")
    
    for e in range(episodes):
        state, _ = env.reset()
        done = False
        score = 0
        
        while not done:
            action = agent.act(state)
            next_state, reward, done, _, info = env.step(action)
            agent.step(state, action, reward, next_state, done)
            state = next_state
            score += reward
            
        if (e+1) % 500 == 0:
            print(f"Episode {e+1}/{episodes} | Epsilon: {agent.epsilon:.3f}")
            
    return agent

def evaluate_agent(agent, episodes=500):
    env = VerificationEnv(random_seed=101) # new seed for eval
    
    correct_fraud = 0
    total_fraud = 0
    correct_genuine = 0
    total_genuine = 0
    deep_dives = 0
    
    print("\nStarting Evaluation...")
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        is_fraud = env.current_candidate["is_fraud"]
        
        if is_fraud:
            total_fraud += 1
        else:
            total_genuine += 1
            
        while not done:
            # Eval mode: greedy actions (epsilon=0)
            action = agent.act(state, eval_mode=True)
            if action == 2:
                deep_dives += 1
            next_state, reward, done, _, info = env.step(action)
            state = next_state
            
            # If terminal action taken
            if done:
                if action == 1 and is_fraud:
                    correct_fraud += 1
                elif action == 0 and not is_fraud:
                    correct_genuine += 1
                    
    precision = correct_fraud / (correct_fraud + (total_genuine - correct_genuine)) if (correct_fraud + (total_genuine - correct_genuine)) > 0 else 0
    recall = correct_fraud / total_fraud if total_fraud > 0 else 0
    
    print("=== Evaluation Results ===")
    print(f"Evaluated {episodes} candidates ({total_fraud} Fraud, {total_genuine} Genuine)")
    print(f"Fraud Detection Recall (Caught Frauds): {correct_fraud}/{total_fraud} ({recall:.2%})")
    print(f"Genuine Approval (Passed Reals): {correct_genuine}/{total_genuine} ({correct_genuine/total_genuine:.2%})")
    print(f"Precision on Fraud Flags: {precision:.2%}")
    print(f"Avg Deep Dives per candidate: {deep_dives/episodes:.2f}")

if __name__ == "__main__":
    trained_agent = train_agent(episodes=3000)
    evaluate_agent(trained_agent, episodes=1000)
