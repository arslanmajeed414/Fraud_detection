# Knowledge Integrity & Expert Verification Engine
## Part 1: Strategy Memo

### Thesis
The fundamental premise of our Knowledge Integrity Engine is that while large language models can flawlessly synthesize technical jargon and high-level architectural concepts, they struggle to natively replicate the messy, non-linear trajectory of true human expertise. Fraudulent "ChatGPT experts" exhibit distinct signals in both their historical profile deltas and live screening responses that differentiate them from genuine practitioners.

### Feature Engineering
Our system relies on extracting three categories of signals to differentiate natural career growth from fabricated expertise:

1. **Profile Deltas (Unearned Velocity):** 
   - *Seniority Jumping:* A sudden jump from an unrelated junior role to a highly specialized senior role without transition periods.
   - *Keyword Burstiness:* Adding a massive cluster of trending terms (e.g., "GenAI", "LLM", "RAG", "VectorDB") to older, unrelated roles in a short period.
   
2. **Web Signals (Digital Footprint Anomalies):**
   - *Ghost Presence:* Claiming deep technical expertise with absolutely zero footprint on GitHub, StackOverflow, or technical blogs before the AI boom.
   - *Identity fabrication:* Hits on reverse image search for stock photos.

3. **Screening Discrepancies (The "LLM Trap"):**
   - *The Abstraction Ratio:* LLMs excel at generic, high-level summaries ("I used React because it is fast"). Genuine experts usually communicate with a mix of high-level context and specific low-level friction ("I had to memoize component X because the list re-renders caused memory leaks"). High abstraction without low-level friction is a prime fraudulent indicator.
   - *Response Latency:* Perfect grammar produced with unnatural speed or completely uniform pacing in chat-based screenings.

### The RL Framework
Evaluating an expert is modeled as a sequential, partially observable Markov Decision Process (POMDP). The verification engine acts as an agent whose objective is to accurately classify candidates while minimizing the cost of investigation.
- **State:** A feature vector consisting of profile anomalies, web signals, and screening scores.
- **Actions:** The agent chooses to `Pass` (genuine), `Flag` (fraud), or `Deep Dive`. The `Deep Dive` action acts as an active information-gathering step (e.g., requesting a live technical screening or more data), revealing hidden state variables at a set cost.
- **Rewards:** Asymmetric structure. False Positives (flagging a genuine expert) and False Negatives (passing a fraudulent expert) are heavily penalized. Correct classifications are rewarded. The agent must learn the optimal threshold for when to invest in a `Deep Dive` or confidently `Pass` or `Flag`.

---

## Bonus Challenge: Multi-Modal "Live" Evaluator

In a live video interview setting, diagnosing a "ChatGPT expert" shifts from static profiling to analyzing real-time cognitive and behavioral dissonance. The RL model must evolve to process streaming multi-modal data where discrepancies between verbal output and physical execution become the primary indicators of fraud.

### The Cues (Multi-Modal Signals)
1. **Visual (Eye-Tracking & Gaze):**
   - *The "Teleprompter" Gaze:* Rhythmic, side-to-side reading patterns followed by speaking, contrasting with the natural upward/wandering gaze humans use when actively retrieving complex technical memories.
2. **Audio (Latency & Rhythm):**
   - *Cognitive Dissonance Latency:* A noticeable, repeating delay (e.g., waiting for transcription and LLM generation) before answering complex architectural questions, compared to the immediate, organic start-stop flow of normal conversational thinking.
3. **Screen (Navigation & Execution):**
   - *Tab-Switching Frequency:* High frequency of swapping to hidden tabs or specific typing cadences (copy-pasting) immediately before delivering a highly polished answer, completely incongruent with live IDE coding behavior.

### The RL Training (Real-Time Detection)
To train an RL model to detect fraudulent answers in real-time, the model must transition from discrete step evaluations to continuous or high-frequency sequential decisions.
- **Windowed State Representation:** The model receives rolling windows (e.g., 5-second intervals) of multi-modal features: [Avg Screen Switches, Gaze Deviation Index, Audio Delay].
- **Dynamic Action Space:** Instead of a single final decision, the agent decides sequentially to `Increase Heat` (e.g., prompt the interviewer to ask a highly specific curveball question) or `Continue Listening`. 
- **Reward Signal:** The agent is trained on a simulated environment seeded with historical data of known fraudulent vs. genuine interviews. It is rewarded for isolating the definitive multi-modal cue (e.g., the precise moment eye-tracking diverged from screen content) that accurately predicts the final fraud outcome, minimizing the time (and cost) required for an interviewer to reach a conclusive decision.
