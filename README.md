
# Experiment 06: Solving a Stochastic Grid-World Markov Decision Process Using Value Iteration and Policy Iteration

**Name:** Logesh N.A  
**Register Number:** 212223240078

## Aim

To solve a stochastic Grid-World Markov Decision Process using Value Iteration and Policy Iteration to find the optimal utilities and policy.

## Algorithm

1. Import the NumPy library.
2. Create a 3 × 4 Grid-World environment.
3. Define the rewards, goal, trap and blocked cell.
4. Define the available actions: UP, DOWN, LEFT and RIGHT.
5. Define the movement probabilities.
6. Create a function to calculate the next state.
7. Calculate the expected utility of each action.
8. Implement Value Iteration to calculate the optimal utility of each state.
9. Implement Policy Iteration using policy evaluation and policy improvement.
10. Extract the optimal policy.
11. Display the utility table and policy.

## Requirements

```bash
pip install numpy
```

## Program

```python
import numpy as np

# 1. Create Grid-World
rows = 3
cols = 4

# 2. Define rewards
R = np.full((rows, cols), -0.04)

R[2, 3] = 1.0     # Goal
R[1, 3] = -1.0    # Trap

terminals = [(2, 3), (1, 3)]

actions = ["UP", "DOWN", "LEFT", "RIGHT"]

gamma = 1.0
epsilon = 0.0001


# 3. Define movement rules
def get_next_state(r, c, action):

    if action == "UP":
        nr, nc = r + 1, c

    elif action == "DOWN":
        nr, nc = r - 1, c

    elif action == "LEFT":
        nr, nc = r, c - 1

    else:
        nr, nc = r, c + 1

    # Check boundaries
    if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
        return r, c

    # Check blocked cell
    if (nr, nc) == (1, 1):
        return r, c

    return nr, nc


# 4. Define movement probabilities
def get_action_distribution(action):

    if action == "UP":
        return "UP", "LEFT", "RIGHT"

    elif action == "DOWN":
        return "DOWN", "RIGHT", "LEFT"

    elif action == "LEFT":
        return "LEFT", "DOWN", "UP"

    else:
        return "RIGHT", "UP", "DOWN"


# 5. Calculate expected utility
def expected_utility(U, r, c, action):

    intended, left, right = get_action_distribution(action)

    r1, c1 = get_next_state(r, c, intended)
    r2, c2 = get_next_state(r, c, left)
    r3, c3 = get_next_state(r, c, right)

    value = (
        0.8 * U[r1, c1] +
        0.1 * U[r2, c2] +
        0.1 * U[r3, c3]
    )

    return value


# 6. Extract optimal policy
def extract_policy(U):

    policy = {}

    for r in range(rows):
        for c in range(cols):

            if (r, c) in terminals:

                if (r, c) == (2, 3):
                    policy[(r, c)] = "GOAL"
                else:
                    policy[(r, c)] = "TRAP"

                continue

            best_action = max(
                actions,
                key=lambda a: expected_utility(U, r, c, a)
            )

            policy[(r, c)] = best_action

    return policy


# 7. Value Iteration
def value_iteration():

    U = np.zeros((rows, cols))

    for r, c in terminals:
        U[r, c] = R[r, c]

    while True:

        U_new = U.copy()
        delta = 0

        for r in range(rows):
            for c in range(cols):

                if (r, c) in terminals:
                    continue

                values = []

                for action in actions:

                    value = expected_utility(
                        U, r, c, action
                    )

                    values.append(value)

                U_new[r, c] = (
                    R[r, c] + gamma * max(values)
                )

                delta = max(
                    delta,
                    abs(U_new[r, c] - U[r, c])
                )

        U = U_new

        if delta < epsilon:
            break

    return U, extract_policy(U)


# 8. Policy Iteration
def policy_iteration():

    U = np.zeros((rows, cols))

    for r, c in terminals:
        U[r, c] = R[r, c]

    # Initialize policy
    policy = {}

    for r in range(rows):
        for c in range(cols):

            if (r, c) == (2, 3):
                policy[(r, c)] = "GOAL"

            elif (r, c) == (1, 3):
                policy[(r, c)] = "TRAP"

            else:
                policy[(r, c)] = "UP"

    while True:

        # Policy Evaluation
        while True:

            U_new = U.copy()
            delta = 0

            for r in range(rows):
                for c in range(cols):

                    if (r, c) in terminals:
                        continue

                    action = policy[(r, c)]

                    U_new[r, c] = (
                        R[r, c] +
                        gamma * expected_utility(
                            U, r, c, action
                        )
                    )

                    delta = max(
                        delta,
                        abs(U_new[r, c] - U[r, c])
                    )

            U = U_new

            if delta < epsilon:
                break

        # Policy Improvement
        stable = True

        for r in range(rows):
            for c in range(cols):

                if (r, c) in terminals:
                    continue

                old_action = policy[(r, c)]

                best_action = max(
                    actions,
                    key=lambda a: expected_utility(
                        U, r, c, a
                    )
                )

                policy[(r, c)] = best_action

                if old_action != best_action:
                    stable = False

        if stable:
            break

    return U, policy


# 9. Select the algorithm

# Use Value Iteration
U, policy = value_iteration()

# To use Policy Iteration instead,
# comment the above line and uncomment:
# U, policy = policy_iteration()


# 10. Display results
print("Final Utility Table:")

print(np.round(np.flipud(U), 3))

print("\nOptimal Policy:")

policy_grid = np.empty((rows, cols), dtype=object)

for r in range(rows):
    for c in range(cols):

        policy_grid[r, c] = policy[(r, c)]

print(np.flipud(policy_grid))
```

## output

<img width="600" height="244" alt="image" src="https://github.com/user-attachments/assets/e39fdf0a-8d24-48c1-9300-ca58c85d0d45" />


## Result

Thus, the Grid-World MDP was successfully solved using Value Iteration. The optimal utilities and policy were obtained, guiding the agent toward the goal while avoiding the trap.
