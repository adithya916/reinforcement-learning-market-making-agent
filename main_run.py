try:
    import gymnasium as gym
except ImportError:
    import gym

import numpy as np
import torch
from mm_env import MarketMakingEnv
from ppo_agent import PPOAgent, AvellanedaStoikovAgent
import pandas as pd

def train_ppo(env_name, total_timesteps=100000):
    env = MarketMakingEnv()
    
    # State and Action dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Initialize PPO Agent
    ppo_agent = PPOAgent(state_dim, action_dim, lr=0.0003, gamma=0.99, K_epochs=4, eps_clip=0.2)
    
    # Training parameters
    update_timestep = 2000      # update policy every n timesteps
    print_freq = 5000           # print avg reward in the interval
    time_step = 0
    
    print("============================================================================================")
    print(f"Starting Training: {total_timesteps} Time Steps")
    print("============================================================================================")
    
    while time_step < total_timesteps:
        state, _ = env.reset()
        current_ep_reward = 0
        done = False
        
        while not done:
            # Select action with PPO
            action, logprob = ppo_agent.select_action(state)
            
            # Step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Save data for PPO update
            ppo_agent.store_transition(state, action, logprob, reward, done)
            
            state = next_state
            current_ep_reward += reward
            time_step += 1
            
            # Update PPO agent
            if time_step % update_timestep == 0:
                ppo_agent.update()
                
            # Logging
            if time_step % print_freq == 0:
                print(f"Time Step: {time_step} / {total_timesteps} ... Last Episode Reward: {current_ep_reward:.2f}")
                
            if done:
                break
                
    print("Training Finished.")
    return ppo_agent

def run_simulation(agent, env, num_episodes=100, is_ppo=True):
    """
    Runs simulation for a given agent and returns metrics.
    Ensures identical seeds can be used if handled externally, 
    but here we just run 'num_episodes' times.
    """
    episode_pnls = []
    all_inventories = []
    
    for i in range(num_episodes):
        # We use a fixed seed sequence for reproducibility if needed, 
        # but for MC we just let it run.
        # To strictly compare PPO vs AS on SAME data, we should control seeds outside or here.
        # Let's use i as seed for fair comparison across agents if called sequentially with same i.
        seed = 42 + i
        state, _ = env.reset(seed=seed)
        done = False
        
        ep_pnl = 0
        # Inventory tracking
        episode_invs = []
        
        while not done:
            if is_ppo:
                action, _ = agent.select_action(state)
            else:
                # AS Agent
                action = agent.get_action(state)
            
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            state = next_state
            
            # Track PnL (Total wealth change or sum of rewards? Prompt says PnL Metrics)
            # Usually Reward = PnL - Penalties. We want pure PnL.
            # info['delta_pnl'] contains the raw PnL step.
            ep_pnl += info['delta_pnl']
            episode_invs.append(info['inventory'])
            
        episode_pnls.append(ep_pnl)
        all_inventories.extend(episode_invs)
        
    return episode_pnls, all_inventories

def calculate_metrics(ppo_pnls, ppo_invs, as_pnls, as_invs):
    # 1. Sharpe Ratio (Annualized, 252 days)
    # Sharpe = Mean(Daily PnL) / Std(Daily PnL) * sqrt(252)
    ppo_mean = np.mean(ppo_pnls)
    ppo_std = np.std(ppo_pnls)
    ppo_sharpe = (ppo_mean / (ppo_std + 1e-9)) * np.sqrt(252)
    
    as_mean = np.mean(as_pnls)
    as_std = np.std(as_pnls)
    as_sharpe = (as_mean / (as_std + 1e-9)) * np.sqrt(252)
    
    # 2. PnL Outperformance
    # (Mean PnL PPO / Mean PnL AS) - 1
    # Handle division by zero or negative AS PnL carefully if signs differ
    # Assuming positive PnL for baseline for simple formula, otherwise regular relative diff
    pnl_outperformance = (ppo_mean / as_mean - 1) * 100 if as_mean != 0 else 0.0
    
    # 3. Inventory Neutrality
    # % time inventory within +/- 10
    ppo_neutral_count = np.sum(np.abs(ppo_invs) <= 10)
    ppo_neutrality = (ppo_neutral_count / len(ppo_invs)) * 100
    
    as_neutral_count = np.sum(np.abs(as_invs) <= 10)
    as_neutrality = (as_neutral_count / len(as_invs)) * 100
    
    return {
        "PPO": {
            "Mean Daily PnL": ppo_mean,
            "Sharpe Ratio": ppo_sharpe,
            "Inventory Neutrality (%)": ppo_neutrality
        },
        "AS (Baseline)": {
            "Mean Daily PnL": as_mean,
            "Sharpe Ratio": as_sharpe,
            "Inventory Neutrality (%)": as_neutrality
        },
        "Comparison": {
            "PnL Outperformance (%)": pnl_outperformance
        }
    }

if __name__ == "__main__":
    # 1. Train PPO
    trained_ppo = train_ppo("MarketMaking-v0", total_timesteps=100000)
    
    # 2. Initialize Baseline
    as_agent = AvellanedaStoikovAgent()
    
    # 3. Run Validation
    # We use a fresh environment for validation
    val_env = MarketMakingEnv()
    
    print("\nRunning Validation Rollouts (100 Episodes)...")
    
    # Run PPO
    ppo_pnls, ppo_invs = run_simulation(trained_ppo, val_env, num_episodes=100, is_ppo=True)
    
    # Run AS Baseline
    as_pnls, as_invs = run_simulation(as_agent, val_env, num_episodes=100, is_ppo=False)
    
    # 4. Calculate and Report Metrics
    metrics = calculate_metrics(ppo_pnls, ppo_invs, as_pnls, as_invs)
    
    print("\n=================================================")
    print("             FINAL PERFORMANCE REPORT            ")
    print("=================================================")
    
    print(f"PPO Agent:")
    print(f"  Mean PnL:             {metrics['PPO']['Mean Daily PnL']:.4f}")
    print(f"  Sharpe Ratio:         {metrics['PPO']['Sharpe Ratio']:.4f}")
    print(f"  Inv. Neutrality:      {metrics['PPO']['Inventory Neutrality (%)']:.2f}%")
    
    print(f"\nAvellaneda-Stoikov (Baseline):")
    print(f"  Mean PnL:             {metrics['AS (Baseline)']['Mean Daily PnL']:.4f}")
    print(f"  Sharpe Ratio:         {metrics['AS (Baseline)']['Sharpe Ratio']:.4f}")
    print(f"  Inv. Neutrality:      {metrics['AS (Baseline)']['Inventory Neutrality (%)']:.2f}%")
    
    print(f"\nComparison:")
    print(f"  PPO vs AS Outperformance: {metrics['Comparison']['PnL Outperformance (%)']:.2f}%")
    print("=================================================")

