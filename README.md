# TP 1 : Apprentissage par Renforcement - L'Équation de Bellman sur GridWorld

Master SDIA - SMA ET IAD

---

## Table of Contents

1. [Concept 1: The Bellman Equation](#concept-1-the-bellman-equation)
2. [Concept 2: Value Iteration](#concept-2-value-iteration)
3. [Concept 3: Threshold and Convergence](#concept-3-threshold-and-convergence)
4. [The Assignment](#the-assignment)
5. [Code Explanation](#code-explanation)
6. [How to Run](#how-to-run)

---

## Concept 1: The Bellman Equation

### What is "Value"?

**Value = How good is it to be somewhere?**

Imagine you're a taxi driver thinking about which neighborhood to wait in:

```
Neighborhood A (Near airport)  → Lots of passengers, good tips  → HIGH VALUE
Neighborhood B (Empty suburbs) → Few passengers, long waits     → LOW VALUE
Neighborhood C (Near hotel)    → Some passengers, medium tips   → MEDIUM VALUE
```

The **value** of each location answers: "How much reward will I get if I start here?"

In Reinforcement Learning, **Value tells the agent which states are "worth" being in.**

---

### The Formula

```
V(s) = max_a [ R(s,a) + γ × V(s') ]
```

| Symbol | Name | Meaning |
|--------|------|---------|
| V(s) | Value | How good is state s? |
| max_a | Best action | Choose the optimal move |
| R(s,a) | Reward | Immediate payoff for taking action a |
| γ (gamma) | Discount factor | How much we value future rewards (0 to 1) |
| V(s') | Next state value | Value of the state we land in |

---

### Simple Example: A Straight Path

Imagine a path with 5 positions:

```
[Start] → [1] → [2] → [3] → [Goal: +10]
```

**Question:** What is the value of each position?

**Intuition:**
- From [3], you reach the Goal and get +10, but the step costs -1
- From [2], you go to [3], then to Goal...

**Calculation (without discount, γ=1):**

```
V(Goal)  = +10 (terminal state)
V([3])   = -1 (step) + V(Goal) = -1 + 10 = 9
V([2])   = -1 (step) + V([3])  = -1 + 9  = 8
V([1])   = -1 (step) + V([2])  = -1 + 8  = 7
V(Start) = -1 (step) + V([1])  = -1 + 7  = 6
```

**This IS the Bellman equation!** Each state's value depends on:
1. The immediate reward
2. The value of the next state

---

### What is γ (Gamma) - The Discount Factor?

**Question:** Would you prefer €100 today or €100 next year?

Most people prefer €100 today because:
- Uncertainty (you might not get it later)
- Opportunity cost (you could invest it now)

**Gamma captures this preference for sooner rewards:**

| γ Value | Meaning |
|---------|---------|
| γ = 1.0 | Future rewards are just as good as immediate ones |
| γ = 0.9 | Future rewards are worth 90% of immediate ones |
| γ = 0.5 | Future rewards are worth only half |
| γ = 0 | Only care about immediate reward (short-sighted) |

**With γ = 0.9:**

```
V([3]) = -1 + 0.9 × 10  = 8.0
V([2]) = -1 + 0.9 × 8.0 = 6.2
V([1]) = -1 + 0.9 × 6.2 = 4.58
```

States far from the goal have lower values because we're "impatient."

---

### What is max_a? (Choosing the Best Action)

When you have **multiple choices**, pick the best one!

Example:

```
                [Bad path: -5]
                     ↑
[Start] → [1] → [2] → [3] → [Goal: +10]
```

From [2], you have 2 actions:
- **Action UP:** Go to Bad path → Value = -5
- **Action RIGHT:** Go to [3] → Value = 9

```
V([2]) = max( V(Bad path), V([3]) )
       = max( -5, 9 )
       = 9  ← We choose the better option!
```

---

## Concept 2: Value Iteration

### The Problem

We have the Bellman equation, but there's a catch: **V(s) depends on V(s'), which we don't know yet!**

### The Solution: Iterate!

1. **Start:** Assume all values = 0
2. **Repeat:** Update each value using Bellman equation
3. **Stop:** When values stop changing

### Visual Example

```
Iteration 1:        Iteration 3:        Final (Converged):
   0    0    0    0     0    0   2.9  4.4     1.2  2.5  3.9  5.4
   0  ####   0    0     0  ####  4.4  6.6     2.5 ####  5.4  7.1
   0  ####   0    9    2.9 ####  6.6  9.0     3.9 ####  7.1  9.0
   0    0    9  GOAL   4.4  6.6  9.0 GOAL     5.4  7.1  9.0 GOAL

   ↑                    ↑                      ↑
 All zeros         Values spreading      Fully converged
                   from goal
```

**The goal's value spreads backwards like ripples in water!**

---

## Concept 3: Threshold and Convergence

### What is Delta?

**Delta** = the biggest change in any cell's value during one iteration.

| Iteration | Delta | Meaning |
|-----------|-------|---------|
| 1 | 9.0 | Big changes (learning fast) |
| 2 | 8.1 | Still changing a lot |
| 3 | 7.29 | Changes getting smaller |
| ... | ... | ... |
| 7 | 0.00005 | Almost no change |

### What is Threshold?

**Threshold = "When should we stop?"**

```python
if delta < threshold:
    print("Converged!")
    break
```

- **Threshold = 0.0001** means: "Stop when the biggest change is less than 0.0001"
- Values are **stable enough** - more iterations won't change them significantly

### Why Do We Need Threshold?

**Problem without threshold:**
- Values might never be *exactly* perfect (floating point math)
- We could iterate forever

**Solution:**
- Stop when values are "close enough"

| Threshold | Precision | Iterations | Speed |
|-----------|-----------|------------|-------|
| 0.1 | Low | ~3 | Fast |
| 0.0001 | Medium | ~7 | Normal |
| 0.000001 | High | ~15 | Slow |

---

## The Assignment

### GridWorld Environment

```
    0     1     2     3
  ┌─────┬─────┬─────┬─────┐
0 │  S  │     │     │     │   S = Start (0,0)
  ├─────┼─────┼─────┼─────┤
1 │     │ ### │     │     │   ### = Obstacle (wall)
  ├─────┼─────┼─────┼─────┤
2 │     │ ### │     │     │   G = Goal (3,3)
  ├─────┼─────┼─────┼─────┤
3 │     │     │     │  G  │
  └─────┴─────┴─────┴─────┘
```

### Rules

| Element | Details |
|---------|---------|
| Grid size | 4×4 |
| Start | (0,0) |
| Goal | (3,3) with reward +10 |
| Step cost | -1 per move |
| Actions | ↑ ↓ ← → (deterministic) |
| Obstacles | (1,1) and (2,1) |

### Actions

```python
"↑": (-1, 0)  # Up: decrease row
"↓": (1, 0)   # Down: increase row
"←": (0, -1)  # Left: decrease column
"→": (0, 1)   # Right: increase column
```

---

## Code Explanation

### File Structure

```
gridworld_bellman.py
├── class GridWorld          # The environment
├── value_iteration()        # Bellman equation algorithm
├── extract_policy()         # Get best action for each state
├── print_values()           # Display value grid
├── print_policy()           # Display policy grid
├── trace_optimal_path()     # Show path from start to goal
└── main                     # Run everything
```

---

### 1. GridWorld Class

**Purpose:** Define the environment (grid, actions, rewards)

```python
class GridWorld:
    def __init__(self):
        self.grid_size = 4
        self.start = (0, 0)
        self.goal = (3, 3)
        self.obstacles = [(1, 1), (2, 1)]
        self.actions = {"↑": (-1, 0), "↓": (1, 0), "←": (0, -1), "→": (0, 1)}
        self.step_reward = -1
        self.goal_reward = 10
```

**Key Methods:**

| Method | What it does |
|--------|--------------|
| `is_valid_state(state)` | Check if a cell is inside grid and not a wall |
| `get_next_state(state, action)` | Calculate where an action leads |
| `get_reward(state, action, next_state)` | Return -1 for steps, +9 for reaching goal |
| `get_all_states()` | Return list of all valid cells |

---

### 2. Value Iteration Function

**Purpose:** Compute V(s) for all states using Bellman equation

```python
def value_iteration(env, gamma=0.9, threshold=0.0001, max_iterations=1000):
```

**Step-by-step:**

```python
# Step 1: Initialize all values to 0
V = {}
for state in env.get_all_states():
    V[state] = 0.0

# Step 2: Iterate until convergence
for iteration in range(max_iterations):
    delta = 0  # Track maximum change

    for state in env.get_all_states():
        # Skip goal (terminal state)
        if state == env.goal:
            continue

        # Step 3: Calculate value for each action
        action_values = []
        for action in env.actions:
            next_state = env.get_next_state(state, action)
            reward = env.get_reward(state, action, next_state)

            # Bellman: R(s,a) + γ × V(s')
            value = reward + gamma * V[next_state]
            action_values.append(value)

        # Step 4: Take maximum (best action)
        best_value = max(action_values)

        # Track change
        delta = max(delta, abs(best_value - V[state]))
        V[state] = best_value

    # Step 5: Check convergence
    if delta < threshold:
        break

return V
```

---

### 3. Extract Policy Function

**Purpose:** Find the best action for each state

```python
def extract_policy(env, V, gamma=0.9):
    policy = {}

    for state in env.get_all_states():
        best_action = None
        best_value = float("-inf")

        # Try each action, pick the one with highest value
        for action in env.actions:
            next_state = env.get_next_state(state, action)
            reward = env.get_reward(state, action, next_state)
            value = reward + gamma * V[next_state]

            if value > best_value:
                best_value = value
                best_action = action

        policy[state] = best_action

    return policy
```

---

### 4. Output Example

**Values:**
```
   1.22    2.47    3.85    5.39
   2.47   ####     5.39    7.10
   3.85   ####     7.10    9.00
   5.39    7.10    9.00   GOAL
```

**Policy (optimal actions):**
```
 S↓    →    ↓    ↓
  ↓   ###   ↓    ↓
  ↓   ###   ↓    ↓
  →    →    →    G
```

**Optimal Path:**
```
(0,0) → (1,0) → (2,0) → (3,0) → (3,1) → (3,2) → (3,3)
Total: 6 steps
```

---

## How to Run

```bash
python gridworld_bellman.py
```

**Parameters you can modify:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gamma` | 0.9 | Discount factor |
| `threshold` | 0.0001 | Convergence threshold |
| `obstacles` | [(1,1), (2,1)] | Wall positions |

---

## Summary

| Concept | Formula/Meaning |
|---------|-----------------|
| **Bellman Equation** | V(s) = max_a [ R(s,a) + γ × V(s') ] |
| **Value V(s)** | How good is state s? |
| **Gamma γ** | Discount for future rewards |
| **max_a** | Choose the best action |
| **Value Iteration** | Repeat Bellman until convergence |
| **Threshold** | Stop when changes < threshold |
| **Policy** | Best action for each state |
