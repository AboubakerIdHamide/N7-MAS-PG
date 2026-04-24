# TP 2 : Apprentissage par Renforcement - Q-Learning sur GridWorld

Master SDIA - SMA ET IAD

---

## Table of Contents

1. [Concept 1: Q-Learning - Learning from Experience](#concept-1-q-learning---learning-from-experience)
2. [Concept 2: The Q-Value (Quality)](#concept-2-the-q-value-quality)
3. [Concept 3: Exploration vs Exploitation](#concept-3-exploration-vs-exploitation)
4. [Concept 4: Deep Q-Learning (DQN)](#concept-4-deep-q-learning-dqn)
5. [Q-Learning vs Value Iteration](#q-learning-vs-value-iteration)
6. [The Assignment](#the-assignment)
7. [Code Explanation](#code-explanation)
8. [How to Run](#how-to-run)

---

## Concept 1: Q-Learning - Learning from Experience

### What is Q-Learning?

**Q-Learning = Learning by trial and error, without a map!**

Imagine you're a tourist in a new city trying to find the best restaurant:

```
Strategy A (Value Iteration): Get a complete map with all ratings → Plan the best route
Strategy B (Q-Learning):      Just start walking, try restaurants, remember which were good!
```

**Q-Learning is Strategy B** - you learn from experience, not from a pre-existing model.

---

### A Real-Life Example: Finding the Best Coffee Shop

Imagine you just moved to a new neighborhood:

```
Day 1:  Try Coffee Shop A → Bad coffee  → Remember: "A is bad"
Day 2:  Try Coffee Shop B → Great coffee! → Remember: "B is great!"
Day 3:  Try Coffee Shop C → Okay coffee → Remember: "C is okay"
Day 4:  Go back to B (exploit knowledge) → Still great!
Day 5:  Try Coffee Shop D (explore more) → Amazing coffee!
```

**This IS Q-Learning!** You:
1. **Try actions** (visit coffee shops)
2. **Get rewards** (good or bad coffee)
3. **Update your knowledge** (remember which are good)
4. **Use that knowledge** to make better decisions

---

### Why "Model-Free"?

| Approach | What You Need | Example |
|----------|---------------|---------|
| **Model-Based** (Value Iteration) | A complete map of the world | GPS with all roads |
| **Model-Free** (Q-Learning) | Just try and learn | Walking around, remembering paths |

**Q-Learning doesn't need to know:**
- Where actions lead (transition probabilities)
- What the complete reward structure is

**It just needs to:**
- Take actions
- Observe results
- Learn from them!

---

## Concept 2: The Q-Value (Quality)

### What is Q(s, a)?

**Q(s, a) = "How good is it to take action `a` in state `s`?"**

Think of it like a review score:

```
State: "At home"
  Q(home, go_to_work)   = 5.0   → Expected reward for going to work
  Q(home, go_to_gym)    = 7.0   → Expected reward for going to gym
  Q(home, stay_in_bed)  = 2.0   → Expected reward for staying in bed

Best action from home? → Go to gym (highest Q-value!)
```

**Q-values answer:** "If I'm in state `s` and take action `a`, then act optimally afterwards, what total reward will I get?"

---

### The Q-Learning Update Formula

```
Q(s, a) ← Q(s, a) + α × [reward + γ × max(Q(s', a')) - Q(s, a)]
                         └─────────────────────────────────────┘
                                    The "target"
```

**In plain English:**

```
New Q-value = Old Q-value + Learning Rate × (What I got - What I expected)
```

---

### Breaking Down the Formula

| Symbol | Name | Meaning | Analogy |
|--------|------|---------|---------|
| `Q(s,a)` | Q-Value | Quality of action `a` in state `s` | Your expectation |
| `α` (alpha) | Learning rate | How fast to update (0 to 1) | How much you trust new info |
| `reward` | Immediate reward | What you got right now | Today's paycheck |
| `γ` (gamma) | Discount | Value of future rewards | "Bird in hand vs bush" |
| `max Q(s',a')` | Best next value | Best option from new state | Future potential |

---

### Step-by-Step Example

**Scenario:** Robot learning to navigate a grid

```
State: Position (1,1)
Action: Move Right
Result: Reached (1,2), got reward -1 (step cost)

Current values:
  Q((1,1), Right) = 0        ← Old estimate
  Q((1,2), Up)    = 5        ← Best Q-value from next state
  Q((1,2), Down)  = 3
  Q((1,2), Left)  = 2
  Q((1,2), Right) = 8        ← Maximum!

Parameters: α = 0.5, γ = 0.9
```

**Calculation:**

```
Target = reward + γ × max(Q(s', a'))
       = -1 + 0.9 × 8
       = -1 + 7.2
       = 6.2

New Q((1,1), Right) = 0 + 0.5 × (6.2 - 0)
                    = 0 + 3.1
                    = 3.1
```

**After update:** Q((1,1), Right) = 3.1 (up from 0!)

---

## Concept 3: Exploration vs Exploitation

### The Dilemma

```
You know a restaurant with 7/10 rating...
Do you:
  A) Keep going there? (EXPLOIT - use what you know)
  B) Try a new place? (EXPLORE - might find 10/10... or 1/10)
```

**Both are important:**
- **Only exploit?** → You might miss the best option!
- **Only explore?** → You never use what you learned!

---

### ε-Greedy Strategy (Epsilon-Greedy)

```python
if random() < ε:        # With probability ε (e.g., 30%)
    action = random()   # EXPLORE: try something random
else:                   # With probability 1-ε (e.g., 70%)
    action = best_Q()   # EXPLOIT: do what's known to be best
```

**Example with ε = 0.3:**

```
Roll dice → Get 0.25
0.25 < 0.30? → YES → Explore (random action)

Roll dice → Get 0.85
0.85 < 0.30? → NO → Exploit (best known action)
```

---

### Epsilon Over Time

Usually, we want to **explore more early, exploit more later:**

```
Episode 1:    ε = 0.9  →  90% random  (Know nothing, explore a lot!)
Episode 50:   ε = 0.5  →  50% random  (Learning, balance both)
Episode 100:  ε = 0.1  →  10% random  (Know a lot, mostly exploit)
```

---

## Concept 4: Deep Q-Learning (DQN)

### The Problem with Regular Q-Learning

Q-Learning stores Q-values in a table:

```
Q-Table:
┌──────────┬────────┬─────────┬────────┬─────────┐
│ State    │ Up     │ Down    │ Left   │ Right   │
├──────────┼────────┼─────────┼────────┼─────────┤
│ (0,0)    │ 2.5    │ 3.1     │ 1.0    │ 4.2     │
│ (0,1)    │ 3.2    │ 2.8     │ 4.2    │ 5.1     │
│ (0,2)    │ 4.1    │ 3.5     │ 5.1    │ 6.3     │
│ ...      │ ...    │ ...     │ ...    │ ...     │
└──────────┴────────┴─────────┴────────┴─────────┘
```

**What if the state space is HUGE?**

```
Chess:      10^43 possible states    → Table won't fit in memory!
Video game: Each pixel is part of state → Billions of combinations!
Self-driving car: Continuous sensor data → Infinite states!
```

---

### The Solution: Use a Neural Network!

**Instead of a table, use a neural network to ESTIMATE Q-values:**

```
┌─────────────────────────────────────────────────────────────┐
│                     REGULAR Q-LEARNING                       │
│                                                              │
│   State (1,2) ─────────┐                                     │
│                        ├──► Look up in table ──► Q-values    │
│   Action (Right) ──────┘                                     │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                     DEEP Q-LEARNING                          │
│                                                              │
│                    ┌─────────────────┐                       │
│   State ──────────►│ Neural Network  │──────► Q-values       │
│   (image, sensors) │   (millions of  │        for all        │
│                    │    parameters)  │        actions        │
│                    └─────────────────┘                       │
└─────────────────────────────────────────────────────────────┘
```

**The network learns to GENERALIZE** - it can estimate Q-values for states it has never seen!

---

### DQN Key Innovations

#### 1. Experience Replay

**Problem:** Learning from consecutive experiences is unstable

**Solution:** Store experiences in memory, sample randomly

```
Memory Buffer (like a deck of cards):
┌─────────────────────────────────────────────────────────┐
│ Experience 1: (state, action, reward, next_state)       │
│ Experience 2: (state, action, reward, next_state)       │
│ Experience 3: (state, action, reward, next_state)       │
│ ... thousands of experiences ...                        │
└─────────────────────────────────────────────────────────┘

Training: Shuffle and pick random batch → More stable learning!
```

**Analogy:** Instead of cramming for an exam the night before (learning from recent experiences only), review random flashcards from the whole semester!

---

#### 2. Target Network

**Problem:** The target keeps changing (we're updating Q while using Q)

```
Q(s,a) ← Q(s,a) + α × [r + γ × max Q(s',a') - Q(s,a)]
                             ↑
                       This changes as we learn!
```

**Solution:** Use TWO networks!

```
┌─────────────────┐           ┌─────────────────┐
│  Main Network   │           │ Target Network  │
│  (updates often)│           │ (updates slowly)│
├─────────────────┤           ├─────────────────┤
│ Used to pick    │           │ Used to compute │
│ actions         │           │ target values   │
└─────────────────┘           └─────────────────┘
         ↓                             ↓
    "What to do"              "What to aim for"
```

**Analogy:** Like having a stable goal (target network) while improving your skills (main network). The goal updates periodically but doesn't change every second!

---

### DQN vs Q-Learning Summary

| Feature | Q-Learning | Deep Q-Learning |
|---------|------------|-----------------|
| Q-Value Storage | Table | Neural Network |
| State Space | Small, discrete | Large, continuous |
| Generalization | None | Yes (learns patterns) |
| Memory Use | Grows with states | Fixed (network size) |
| Complexity | Simple | Requires GPU, tuning |
| Example Use | GridWorld | Atari games, robotics |

---

### When to Use Which?

```
Small grid (4x4)?           → Q-Learning (simple, fast)
Video game (pixels)?        → Deep Q-Learning (need generalization)
Continuous states?          → Deep Q-Learning (can't enumerate)
Learning a simple task?     → Q-Learning (easier to debug)
```

---

## Q-Learning vs Value Iteration

| Feature | Q-Learning | Value Iteration |
|---------|------------|-----------------|
| Model Required | No (model-free) | Yes (needs transition probabilities) |
| Learning Type | Online (learns from experience) | Offline (plans before acting) |
| What it Learns | Q(s,a) values | V(s) values |
| Convergence | Requires many episodes | Converges in iterations |
| Use Case | Unknown environments | Known MDPs |

**Visual Comparison:**

```
VALUE ITERATION (Model-Based):
┌─────────────────────────────────────────────┐
│  "I have the map, let me calculate the      │
│   best path before I start walking"         │
│                                             │
│   [Map] → [Calculate] → [Optimal Policy]    │
└─────────────────────────────────────────────┘

Q-LEARNING (Model-Free):
┌─────────────────────────────────────────────┐
│  "I don't have a map, let me walk around    │
│   and figure out the best path by trying"   │
│                                             │
│   [Try] → [Observe] → [Update] → [Repeat]   │
└─────────────────────────────────────────────┘
```

---

## The Assignment

### Project Structure

```
reinforcment-lab/
├── qlearningAgents.py      # Q-Learning and Approximate Q-Learning agents
├── valueIterationAgents.py # Value Iteration agent (model-based)
├── learningAgents.py       # Base classes for learning agents
├── gridworld.py            # GridWorld environment and main entry point
├── mdp.py                  # Markov Decision Process interface
├── environment.py          # Environment interface
├── game.py                 # Game utilities
├── util.py                 # Data structures and helper functions
├── featureExtractors.py    # Feature extractors for approximate Q-learning
├── textGridworldDisplay.py # Text-based display
└── graphicsGridworldDisplay.py # Graphical display (fallback to text)
```

### GridWorld Environment

```
        0       1       2       3
      ┌─────┬───────┬───────┬───────┐
  0   │     │       │       │ +1.0  │   +1.0 = Goal (good terminal)
      ├─────┼───────┼───────┼───────┤
  1   │     │ ##### │       │ -1.0  │   -1.0 = Pit (bad terminal)
      ├─────┼───────┼───────┼───────┤
  2   │ S   │       │       │       │   S = Start position
      └─────┴───────┴───────┴───────┘
            ##### = Wall (impassable)
```

### Available Grids

| Grid | Description |
|------|-------------|
| **BookGrid** (default) | Simple 4x3 grid with +1 and -1 terminal states |
| **BridgeGrid** | Narrow bridge with -100 cliffs on sides |
| **CliffGrid** | Wide cliff at bottom |
| **MazeGrid** | Simple maze to navigate |

---

## Code Explanation

### QLearningAgent

**Purpose:** Learn Q-values from experience

```python
class QLearningAgent:
    def __init__(self):
        self.qValues = Counter()  # Q-value table (initially all zeros)

    def getQValue(self, state, action):
        """Return Q(state, action)"""
        return self.qValues[(state, action)]

    def computeValueFromQValues(self, state):
        """Return max_a Q(state, a)"""
        actions = self.getLegalActions(state)
        if not actions:
            return 0.0
        return max(self.getQValue(state, a) for a in actions)

    def computeActionFromQValues(self, state):
        """Return the best action (argmax_a Q(state, a))"""
        actions = self.getLegalActions(state)
        best_value = self.computeValueFromQValues(state)
        best_actions = [a for a in actions
                        if self.getQValue(state, a) == best_value]
        return random.choice(best_actions)  # Break ties randomly

    def update(self, state, action, nextState, reward):
        """Q-Learning update rule"""
        # Q(s,a) ← Q(s,a) + α × [r + γ × max_a' Q(s',a') - Q(s,a)]
        sample = reward + self.discount * self.computeValueFromQValues(nextState)
        self.qValues[(state, action)] += self.alpha * (sample - self.getQValue(state, action))

    def getAction(self, state):
        """Epsilon-greedy action selection"""
        if random.random() < self.epsilon:
            return random.choice(self.getLegalActions(state))  # Explore
        else:
            return self.computeActionFromQValues(state)        # Exploit
```

---

### ValueIterationAgent (for comparison)

**Purpose:** Compute optimal values using Bellman equation (model-based)

```python
def runValueIteration(self):
    for i in range(self.iterations):
        newValues = Counter()

        for state in self.mdp.getStates():
            if self.mdp.isTerminal(state):
                continue

            # V(s) = max_a [Σ P(s'|s,a) × (R(s,a,s') + γ × V(s'))]
            values = []
            for action in self.mdp.getPossibleActions(state):
                value = sum(
                    prob * (reward + self.discount * self.values[nextState])
                    for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action)
                    for reward in [self.mdp.getReward(state, action, nextState)]
                )
                values.append(value)

            newValues[state] = max(values)

        self.values = newValues
```

---

## How to Run

### Running Q-Learning Agent

```bash
# Basic Q-learning on BookGrid (default)
python3 gridworld.py -a q -k 100

# With text display (no graphics)
python3 gridworld.py -a q -k 100 -t

# Quiet mode (no step-by-step output)
python3 gridworld.py -a q -k 100 -t -q

# Custom parameters
python3 gridworld.py -a q -k 500 -e 0.1 -l 0.5 -d 0.9
```

### Running Value Iteration Agent

```bash
# Value Iteration (model-based planning)
python3 gridworld.py -a value -i 100
```

### Running Random Agent

```bash
python3 gridworld.py -a random -k 10
```

### Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `-a` | Agent type: `q`, `value`, `random` | `random` |
| `-k` | Number of episodes | 1 |
| `-i` | Iterations (value iteration) | 10 |
| `-e` | Epsilon (exploration rate) | 0.3 |
| `-l` | Learning rate (alpha) | 0.5 |
| `-d` | Discount factor (gamma) | 0.9 |
| `-g` | Grid type | BookGrid |
| `-t` | Text-only display | False |
| `-q` | Quiet mode | False |
| `-n` | Noise (action uncertainty) | 0.2 |
| `-r` | Living reward | 0.0 |

### Try Different Grids

```bash
python3 gridworld.py -a q -g MazeGrid -k 100 -t -q
python3 gridworld.py -a q -g BridgeGrid -k 500 -t -q
python3 gridworld.py -a q -g CliffGrid -k 100 -t -q
```

---

## Example Output

After training for 100 episodes on BookGrid:

```
Q-VALUES AFTER 100 EPISODES
    0.66    0.78    0.89    1.00
    0.56       #    0.46   -1.00
    0.45    0.38    0.31    0.02
```

**Interpretation:**
- Highest value (1.00) at the +1 goal state (top-right)
- Negative value (-1.00) at the -1 penalty state
- Values decrease as distance from goal increases
- `#` represents a wall

---

## Summary

| Concept | Formula/Meaning |
|---------|-----------------|
| **Q-Learning** | Learn Q(s,a) from experience without a model |
| **Q-Value** | Q(s,a) = Expected reward for action `a` in state `s` |
| **Update Rule** | Q(s,a) ← Q(s,a) + α × [r + γ × max Q(s',a') - Q(s,a)] |
| **ε-Greedy** | Explore with prob ε, exploit with prob 1-ε |
| **Deep Q-Learning** | Use neural network to estimate Q-values |
| **Experience Replay** | Store and sample random experiences |
| **Target Network** | Separate network for stable targets |

---

## Requirements

- Python 3.x
- No external dependencies (uses only standard library)

## Attribution

This project is based on the Pacman AI projects developed at UC Berkeley.
http://ai.berkeley.edu

## License

Educational use only. See individual files for licensing information.
