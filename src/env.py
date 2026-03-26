import gymnasium as gym
import numpy as np
from gymnasium import spaces
from src.data_gen import CandidateDataGenerator

class VerificationEnv(gym.Env):
    """
    Candidate Verification Environment
    State: 6 features from CandidateDataGenerator
           When initialized, the last two (screening features) are hidden (-1.0).
    Actions: 
        0: Pass (Believe the candidate is genuine)
        1: Flag (Believe the candidate is fraudulent)
        2: Deep Dive (Request screening / ask follow-up questions to reveal hidden features)
    """
    def __init__(self, random_seed=42):
        super(VerificationEnv, self).__init__()
        self.generator = CandidateDataGenerator(random_seed)
        
        # 0: Pass, 1: Flag, 2: Deep Dive
        self.action_space = spaces.Discrete(3)
        
        # The 6 features:
        # [seniority_jump, keyword_burstiness, has_github, reverse_image_hit, abstraction, friction]
        # Bounded between -1 and 1 (with -1 representing hidden/unknown for non-negative features)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        self.current_candidate = None
        self.state = None
        self.deep_dive_taken = False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.generator = CandidateDataGenerator(seed)
            
        self.current_candidate = self.generator.generate_candidate()
        features = self.current_candidate["features"].copy()
        
        # Hide screening features initially (indices 4 and 5)
        features[4] = -1.0
        features[5] = -1.0
        
        self.state = features
        self.deep_dive_taken = False
        
        return self.state, {}

    def step(self, action):
        reward = 0
        terminated = True  # Most actions terminate the episode
        truncated = False
        info = {"is_fraud": self.current_candidate["is_fraud"]}

        is_fraud = self.current_candidate["is_fraud"]

        if action == 2:  # Deep Dive
            if self.deep_dive_taken:
                # Agent shouldn't spam deep dive, give HUGE penalty and terminate
                reward = -100
                terminated = True
            else:
                self.deep_dive_taken = True
                # Reveal the hidden features
                self.state = self.current_candidate["features"].copy()
                reward = -5  # The cost of investing time into a deep dive/technical interview
                terminated = False  # Episode continues, must now decide to Pass or Flag
        elif action == 0:  # Pass
            if is_fraud:
                # False Negative: Hired a ChatGPT expert! Worst outcome.
                reward = -50
            else:
                # True Negative (Pass Genuine): Good hire.
                reward = 20
        elif action == 1:  # Flag
            if is_fraud:
                # True Positive (Catch Fraud): Good catch.
                reward = 50
            else:
                # False Positive (Flag Genuine): Insulted a real expert. Very bad.
                reward = -50
        else:
            raise ValueError(f"Invalid action: {action}")

        return self.state, reward, terminated, truncated, info
