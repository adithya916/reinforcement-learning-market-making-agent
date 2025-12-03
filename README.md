# PPO Market-Making Agent Framework

This repository contains a modular Python/PyTorch framework for a Market-Making Agent using Proximal Policy Optimization (PPO). It features a custom OpenAI Gym environment simulating Limit Order Book (LOB) dynamics, an implementation of a PPO agent, and an Avellaneda-Stoikov heuristic baseline for performance comparison.

## Project Structure

The project is organized into three main modules:

1.  **`mm_env.py` (Phase 1)**: 
    *   **`MarketMakingEnv`**: A custom Gymnasium environment.
    *   **Dynamics**: Simulates mid-price using an Ornstein-Uhlenbeck (OU) process and order execution using a Poisson process dependent on spread.
    *   **State Space**: Inventory, Mid-Price, Time-to-Close, Rolling Volatility.
    *   **Action Space**: 5 discrete quoting strategies (varying spreads).
    *   **Reward**: Risk-averse PnL (penalizing inventory imbalance and transaction costs).

2.  **`ppo_agent.py` (Phase 2)**:
    *   **`PPOAgent`**: A Deep Reinforcement Learning agent implementing the PPO algorithm with Actor-Critic networks.
    *   **`AvellanedaStoikovAgent`**: A baseline agent based on the analytical optimal spread and reservation price formulas (Avellaneda & Stoikov, 2008).

3.  **`main_run.py` (Phase 3)**:
    *   **Training**: Trains the PPO agent for 100,000 steps.
    *   **Validation**: Runs 100 independent Monte Carlo rollouts for both PPO and Baseline agents.
    *   **Metrics**: Calculates and reports Sharpe Ratio, PnL Outperformance, and Inventory Neutrality.

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

To train the agent and run the comparison benchmark:

```bash
python main_run.py
```

### Expected Output
The script will run the training loop and then display a final performance report:

```text
=================================================
             FINAL PERFORMANCE REPORT            
=================================================
PPO Agent:
  Mean PnL:             <value>
  Sharpe Ratio:         <value>
  Inv. Neutrality:      <value>%

Avellaneda-Stoikov (Baseline):
  Mean PnL:             <value>
  Sharpe Ratio:         <value>
  Inv. Neutrality:      <value>%

Comparison:
  PPO vs AS Outperformance: <value>%
=================================================
```

## Methodology

### Environment Dynamics
- **Price Process**: $dX_t = \theta(\mu - X_t)dt + \sigma dW_t$ (Mean-reverting OU process).
- **Execution**: Probability of filling a limit order decays with the spread size.
- **Reward Function**: $R_t = \Delta PnL - \lambda_1 |Inv_t| - \lambda_2 (Inv_t)^2 - \text{Costs}$.

### Agents
- **PPO**: Learns to map market states (Inventory, Volatility, Time) to optimal spread actions through trial and error.
- **Baseline**: Uses a closed-form approximation for optimal spreads to manage inventory risk.

