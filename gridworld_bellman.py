"""
TP 1 : Apprentissage par Renforcement - L'Équation de Bellman sur GridWorld
Master SDIA

This implementation solves a 4x4 GridWorld using Value Iteration (Bellman Equation).
"""

import numpy as np

# =============================================================================
# STEP 1: GridWorld Environment
# =============================================================================


class GridWorld:
    """
    A 4x4 grid environment where an agent navigates from start to goal.

    Grid Layout:
        0     1     2     3
      ┌─────┬─────┬─────┬─────┐
    0 │  S  │     │     │     │
      ├─────┼─────┼─────┼─────┤
    1 │     │ ### │     │     │
      ├─────┼─────┼─────┼─────┤
    2 │     │ ### │     │     │
      ├─────┼─────┼─────┼─────┤
    3 │     │     │     │  G  │
      └─────┴─────┴─────┴─────┘
    """

    def __init__(self):
        # Grid dimensions
        self.grid_size = 4

        # Special states
        self.start = (0, 0)
        self.goal = (3, 3)

        # Obstacles (walls) - impassable cells
        self.obstacles = [(1, 1), (2, 1)]

        # Actions: name -> (row_change, col_change)
        self.actions = {
            "↑": (-1, 0),  # Up: decrease row
            "↓": (1, 0),  # Down: increase row
            "←": (0, -1),  # Left: decrease column
            "→": (0, 1),  # Right: increase column
        }

        # Rewards
        self.step_reward = -1  # Cost of each step (encourages shortest path)
        self.goal_reward = 10  # Reward for reaching the goal

    def is_valid_state(self, state):
        """Check if a state is within bounds and not an obstacle."""
        row, col = state

        # Check boundaries
        if row < 0 or row >= self.grid_size:
            return False
        if col < 0 or col >= self.grid_size:
            return False

        # Check obstacles
        if state in self.obstacles:
            return False

        return True

    def get_next_state(self, state, action):
        """
        Get the next state after taking an action.
        If the action would lead to invalid state, stay in place.
        """
        row, col = state
        d_row, d_col = self.actions[action]

        new_state = (row + d_row, col + d_col)

        # If new state is invalid, stay in current state
        if not self.is_valid_state(new_state):
            return state

        return new_state

    def get_reward(self, state, action, next_state):
        """
        Get the reward for a transition.
        - Reaching goal: +10
        - Each step: -1
        """
        if next_state == self.goal:
            return self.goal_reward + self.step_reward  # +10 - 1 = +9
        else:
            return self.step_reward  # -1

    def get_all_states(self):
        """Return all valid (non-obstacle) states."""
        states = []
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                state = (row, col)
                if state not in self.obstacles:
                    states.append(state)
        return states


# =============================================================================
# STEP 2: Value Iteration Algorithm (Bellman Equation)
# =============================================================================


def value_iteration(env, gamma=0.9, threshold=0.0001, max_iterations=1000):
    """
    Compute optimal state values using the Bellman Equation.

    V(s) = max_a [ R(s,a) + γ × V(s') ]

    Parameters:
    - env: GridWorld environment
    - gamma: Discount factor (0 to 1)
    - threshold: Convergence threshold
    - max_iterations: Maximum iterations to prevent infinite loops

    Returns:
    - V: Dictionary mapping state -> value
    - history: List of value grids at each iteration (for visualization)
    """

    # Initialize all values to 0
    V = {}
    for state in env.get_all_states():
        V[state] = 0.0

    # Goal state has no future value (terminal state)
    # But we'll let the algorithm compute this naturally

    history = []  # Store history for visualization

    print("=" * 50)
    print("VALUE ITERATION - Bellman Equation")
    print("=" * 50)
    print(f"Gamma (γ) = {gamma}")
    print(f"Convergence threshold = {threshold}")
    print()

    for iteration in range(max_iterations):
        delta = 0  # Track maximum change
        V_new = V.copy()

        for state in env.get_all_states():
            # Skip goal state (terminal)
            if state == env.goal:
                V_new[state] = 0  # No future rewards from goal
                continue

            # Calculate value for each action: R(s,a) + γ × V(s')
            action_values = []

            for action in env.actions:
                next_state = env.get_next_state(state, action)
                reward = env.get_reward(state, action, next_state)

                # Bellman equation: R(s,a) + γ × V(s')
                value = reward + gamma * V[next_state]
                action_values.append(value)

            # V(s) = max_a [ R(s,a) + γ × V(s') ]
            best_value = max(action_values)

            # Track change
            delta = max(delta, abs(best_value - V[state]))

            V_new[state] = best_value

        V = V_new
        history.append(V.copy())

        # Print progress every few iterations
        if iteration < 5 or iteration % 10 == 0:
            print(f"Iteration {iteration + 1}: max change = {delta:.6f}")

        # Check convergence
        if delta < threshold:
            print(f"\n✓ Converged after {iteration + 1} iterations!")
            break

    return V, history


# =============================================================================
# STEP 3: Extract Optimal Policy
# =============================================================================


def extract_policy(env, V, gamma=0.9):
    """
    Extract the optimal policy from the computed values.

    For each state, find the action that maximizes:
    R(s,a) + γ × V(s')

    Returns:
    - policy: Dictionary mapping state -> best action
    """
    policy = {}

    for state in env.get_all_states():
        if state == env.goal:
            policy[state] = "G"  # Goal state
            continue

        best_action = None
        best_value = float("-inf")

        for action in env.actions:
            next_state = env.get_next_state(state, action)
            reward = env.get_reward(state, action, next_state)
            value = reward + gamma * V[next_state]

            if value > best_value:
                best_value = value
                best_action = action

        policy[state] = best_action

    return policy


# =============================================================================
# STEP 4: Visualization
# =============================================================================


def print_values(env, V):
    """Print the value function as a grid."""
    print("\n" + "=" * 40)
    print("STATE VALUES V(s)")
    print("=" * 40)

    for row in range(env.grid_size):
        line = ""
        for col in range(env.grid_size):
            state = (row, col)
            if state in env.obstacles:
                line += "  ####  "
            elif state == env.goal:
                line += "  GOAL  "
            else:
                line += f" {V[state]:6.2f} "
        print(line)
        print()


def print_policy(env, policy):
    """Print the optimal policy as a grid."""
    print("\n" + "=" * 40)
    print("OPTIMAL POLICY π(s)")
    print("=" * 40)

    for row in range(env.grid_size):
        line = ""
        for col in range(env.grid_size):
            state = (row, col)
            if state in env.obstacles:
                line += " ### "
            elif state == env.goal:
                line += "  G  "
            elif state == env.start:
                line += f" S{policy[state]}  "
            else:
                line += f"  {policy[state]}  "
        print(line)
    print()


def print_grid(env):
    """Print the grid structure."""
    print("\n" + "=" * 40)
    print("GRIDWORLD ENVIRONMENT")
    print("=" * 40)
    print(f"Size: {env.grid_size}x{env.grid_size}")
    print(f"Start: {env.start}")
    print(f"Goal: {env.goal}")
    print(f"Obstacles: {env.obstacles}")
    print()

    for row in range(env.grid_size):
        line = ""
        for col in range(env.grid_size):
            state = (row, col)
            if state == env.start:
                line += "  S  "
            elif state == env.goal:
                line += "  G  "
            elif state in env.obstacles:
                line += " ### "
            else:
                line += "  .  "
        print(line)
    print()


def trace_optimal_path(env, policy):
    """Trace and print the optimal path from start to goal."""
    print("\n" + "=" * 40)
    print("OPTIMAL PATH (Start → Goal)")
    print("=" * 40)

    path = [env.start]
    state = env.start
    max_steps = 20  # Prevent infinite loops

    while state != env.goal and len(path) < max_steps:
        action = policy[state]
        next_state = env.get_next_state(state, action)
        path.append(next_state)
        state = next_state

    # Print path
    print("Path:", " → ".join([str(s) for s in path]))
    print(f"Total steps: {len(path) - 1}")

    # Visual representation
    print("\nVisual path:")
    for row in range(env.grid_size):
        line = ""
        for col in range(env.grid_size):
            state = (row, col)
            if state in env.obstacles:
                line += " ### "
            elif state == env.start:
                line += "  S  "
            elif state == env.goal:
                line += "  G  "
            elif state in path:
                idx = path.index(state)
                line += f" ({idx}) "
            else:
                line += "  .  "
        print(line)
    print()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Create environment
    env = GridWorld()

    # Display the grid
    print_grid(env)

    # Run Value Iteration
    gamma = 0.9
    V, history = value_iteration(env, gamma=gamma)

    # Display results
    print_values(env, V)

    # Extract and display policy
    policy = extract_policy(env, V, gamma=gamma)
    print_policy(env, policy)

    # Trace optimal path
    trace_optimal_path(env, policy)

    # Summary
    print("=" * 40)
    print("SUMMARY")
    print("=" * 40)
    print(f"Formula used: V(s) = max_a [ R(s,a) + γ × V(s') ]")
    print(f"Gamma (γ): {gamma}")
    print(f"Step reward: {env.step_reward}")
    print(f"Goal reward: {env.goal_reward}")
    print(f"Value at start V{env.start}: {V[env.start]:.2f}")
