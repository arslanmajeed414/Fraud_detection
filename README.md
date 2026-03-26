# Knowledge Integrity & Expert Verification Engine (PoC)

This repository contains the proof-of-concept for the Knowledge Integrity Engine described in the strategy memo. The engine utilizes synthetic candidate data and standard reinforcement learning techniques to evaluate screening profiles for "ChatGPT experts".

## Project Structure
- `memo.md`: Contains the 1-page Strategy Thesis and the Bonus Challenge response regarding multi-modal video screening.
- `src/data_gen.py`: Synthesizes mock candidate data. It generates specific features reflecting historical profile deltas, web signals, and screening features.
- `src/env.py`: The `gymnasium` environment simulating a sequential verification process. The agent can "Pass", "Flag", or "Deep Dive" (requesting more information at a cost).
- `src/agent.py`: A Deep Q-Network (DQN) implemented in PyTorch that learns to classify candidates optimally over time.
- `main.py`: The main execution script. It initializes the environment, trains the agent for a set number of episodes, and outputs the final evaluation metrics.

## Setup & Running the Simulation

1. **Install Requirements:**
   Make sure you have Python 3.8+ installed. Then install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

2. **Execute the Training Matrix:**
   Simply run the main script to start the training and evaluation loops:
   ```bash
   python main.py
   ```
   
   The console will output the epsilon decay during training and present an evaluation summary detailing:
   - Fraud Detection Recall
   - Genuine Approval Precision
   - Average "Deep Dives" utilized per candidate

### How the Model Works
The agent observes a vector of features representing a candidate. Initially, the intensive screening features are hidden (-1). If the agent decides to "Deep Dive", it incurs a small penalty, but reveals the hidden features, allowing for a much more accurate "Pass" or "Flag" classification. Over time, the PyTorch DQN learns the optimal threshold for performing deep dives versus passing/flagging based solely on initial signals.
