# Reinforcement Learning Lab - Q-Learning on GridWorld

A reinforcement learning project implementing Q-Learning and Value Iteration algorithms on a GridWorld environment. Based on the UC Berkeley Pacman AI projects.

## Project Structure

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

## Q-Learning Algorithm

Q-Learning is a **model-free** reinforcement learning algorithm that learns the value of actions in states without requiring a model of the environment.

### Key Concepts

**Q-Value (Quality)**: `Q(s, a)` represents how good it is to take action `a` in state `s`

**Parameters**:
- **alpha (α)**: Learning rate - how much new info overrides old (0-1)
- **epsilon (ε)**: Exploration rate - probability of random action (0-1)
- **gamma (γ)**: Discount factor - importance of future vs immediate rewards (0-1)

### The Q-Learning Update Formula

```
Q(s, a) ← Q(s, a) + α × [reward + γ × max(Q(s', a')) - Q(s, a)]
```

Where:
- `s` = current state
- `a` = action taken
- `s'` = next state
- `reward` = immediate reward received
- `max(Q(s', a'))` = best possible Q-value from next state

### Action Selection (ε-greedy)

```
if random() < ε:
    action = random_choice(legal_actions)    # Explore
else:
    action = argmax(Q(s, a))                  # Exploit
```

## Usage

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

### Available Grids

- **BookGrid** (default): Simple 4x3 grid with +1 and -1 terminal states
- **BridgeGrid**: Narrow bridge with -100 cliffs on sides
- **CliffGrid**: Wide cliff at bottom
- **MazeGrid**: Simple maze to navigate

```bash
# Try different grids
python3 gridworld.py -a q -g MazeGrid -k 100 -t -q
python3 gridworld.py -a q -g BridgeGrid -k 500 -t -q
python3 gridworld.py -a q -g CliffGrid -k 100 -t -q
```

## Example Output

After training for 100 episodes on BookGrid:

```
Q-VALUES AFTER 100 EPISODES
    0.66    0.78    0.89    1.00
    0.56       #    0.46   -1.00
    0.45    0.38    0.31    0.02
```

The Q-values show:
- Highest value (1.00) at the +1 goal state (top-right)
- Negative value (-1.00) at the -1 penalty state
- Decreasing values as distance from goal increases
- `#` represents a wall

## Understanding the Code

### QLearningAgent (qlearningAgents.py)

```python
class QLearningAgent:
    def __init__(self):
        self.qValues = Counter()  # Q-value table

    def getQValue(self, state, action):
        return self.qValues[(state, action)]

    def update(self, state, action, nextState, reward):
        # Q-learning update
        sample = reward + gamma * max(Q(nextState, a') for all a')
        Q(state, action) += alpha * (sample - Q(state, action))

    def getAction(self, state):
        # Epsilon-greedy action selection
        if random < epsilon:
            return random_action
        else:
            return best_action
```

### ValueIterationAgent (valueIterationAgents.py)

Value Iteration is a **model-based** algorithm that computes optimal values using the Bellman equation:

```
V(s) = max_a [R(s,a) + γ × Σ P(s'|s,a) × V(s')]
```

## Key Differences: Q-Learning vs Value Iteration

| Feature | Q-Learning | Value Iteration |
|---------|------------|-----------------|
| Model Required | No (model-free) | Yes (needs transition probabilities) |
| Learning Type | Online (learns from experience) | Offline (plans before acting) |
| Convergence | Requires many episodes | Converges in iterations |
| Use Case | Unknown environments | Known MDPs |

## Requirements

- Python 3.x
- No external dependencies (uses only standard library)

## Attribution

This project is based on the Pacman AI projects developed at UC Berkeley.
http://ai.berkeley.edu

## License

Educational use only. See individual files for licensing information.
