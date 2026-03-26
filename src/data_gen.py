import numpy as np

class CandidateDataGenerator:
    def __init__(self, random_seed=42):
        self.rng = np.random.default_rng(random_seed)

    def generate_candidate(self, is_fraud=None):
        """
        Generates synthetic features for a candidate.
        If is_fraud is None, randomly assign (50/50).
        """
        if is_fraud is None:
            is_fraud = self.rng.choice([True, False])

        if is_fraud:
            # Profile Deltas
            seniority_jump = self.rng.choice([0, 1], p=[0.2, 0.8])
            keyword_burstiness = self.rng.uniform(0.7, 1.0) # High burst of buzzwords

            # Web Signals
            has_github = self.rng.choice([0, 1], p=[0.8, 0.2]) # Low chance
            reverse_image_hit = self.rng.choice([0, 1], p=[0.7, 0.3]) # High chance it's a stock photo

            # Screening
            abstraction_ratio = self.rng.uniform(0.7, 1.0) # Very high, generalized LLM answers
            technical_friction = self.rng.uniform(0.0, 0.4) # Low technical specifics
        else:
            # Profile Deltas
            seniority_jump = self.rng.choice([0, 1], p=[0.9, 0.1]) # Normal career path
            keyword_burstiness = self.rng.uniform(0.1, 0.5) # Natural keyword addition over time

            # Web Signals
            has_github = self.rng.choice([0, 1], p=[0.2, 0.8]) # High chance
            reverse_image_hit = self.rng.choice([0, 1], p=[0.95, 0.05]) # Real personal photo

            # Screening
            abstraction_ratio = self.rng.uniform(0.3, 0.7) # Balanced explanation
            technical_friction = self.rng.uniform(0.6, 1.0) # High technical specifics/anecdotes

        # The state is returned as a dict. 
        # In a real scenario, this would be computed from raw text/profiles.
        return {
            "is_fraud": is_fraud,
            "features": np.array([
                seniority_jump,           # Discrete 0 or 1
                keyword_burstiness,       # Continuous [0, 1]
                has_github,               # Discrete 0 or 1
                reverse_image_hit,        # Discrete 0 or 1
                abstraction_ratio,        # Continuous [0, 1]
                technical_friction        # Continuous [0, 1]
            ], dtype=np.float32)
        }

    def generate_batch(self, n=1000, fraction_fraud=0.5):
        candidates = []
        for _ in range(n):
            is_fraud = self.rng.random() < fraction_fraud
            candidates.append(self.generate_candidate(is_fraud))
        return candidates

if __name__ == "__main__":
    generator = CandidateDataGenerator(42)
    sample_genuine = generator.generate_candidate(is_fraud=False)
    sample_fraud = generator.generate_candidate(is_fraud=True)
    
    print("Genuine Features:", sample_genuine["features"])
    print("Fraud Features:", sample_fraud["features"])
