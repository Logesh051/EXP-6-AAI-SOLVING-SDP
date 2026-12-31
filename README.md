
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

rows, cols = 3, 4
wall = (1, 1)
terminals = {(0, 3): 1, (1, 3): -1}
actions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
gamma = 0.9
reward = -0.04
states = [(r, c) for r in range(rows) for c in range(cols)
          if (r, c) != wall]

def move(s, a):
    r, c = s[0] + a[0], s[1] + a[1]
    return (r, c) if (r, c) in states else s

def next_value(s, a, u):
    left = actions[(actions.index(a) + 1) % 4]
    right = actions[(actions.index(a) - 1) % 4]
    return (0.8 * u[move(s, a)] +
            0.1 * u[move(s, left)] +
            0.1 * u[move(s, right)])

def value_iteration():
    u = {s: 0 for s in states}
    for s, v in terminals.items():
        u[s] = v

    for _ in range(1000):
        old = u.copy()
        for s in states:
            if s not in terminals:
                u[s] = reward + gamma * max(
                    next_value(s, a, old) for a in actions)
        if max(abs(u[s] - old[s]) for s in states) < 0.001:
            break
    return u

def policy_iteration():
    u = {s: 0 for s in states}
    for s, v in terminals.items():
        u[s] = v

    policy = {s: actions[0] for s in states if s not in terminals}

    for _ in range(100):
        for _ in range(100):
            old = u.copy()
            for s, a in policy.items():
                u[s] = reward + gamma * next_value(s, a, old)

        stable = True
        for s in policy:
            best = max(actions, key=lambda a: next_value(s, a, u))
            if best != policy[s]:
                policy[s] = best
                stable = False
        if stable:
            break
    return u, policy

print("Value Iteration:", value_iteration())
u, policy = policy_iteration()
print("Policy Iteration:", u)
print("Optimal Policy:", policy)
```

## output

<img width="600" height="244" alt="image" src="https://github.com/user-attachments/assets/e39fdf0a-8d24-48c1-9300-ca58c85d0d45" />


## Result

Thus, the Grid-World MDP was successfully solved using Value Iteration. The optimal utilities and policy were obtained, guiding the agent toward the goal while avoiding the trap.
