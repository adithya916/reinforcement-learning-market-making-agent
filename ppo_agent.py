import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.distributions import Categorical

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(ActorCritic, self).__init__()
        
        # Actor: State -> Action Logits
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic: State -> Value
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self):
        raise NotImplementedError
    
    def act(self, state):
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        return action.item(), action_logprob, dist.entropy()
    
    def evaluate(self, state, action):
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=0.0003, gamma=0.99, K_epochs=4, eps_clip=0.2):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        self.policy_old = ActorCritic(state_dim, action_dim)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()
        
        self.buffer_states = []
        self.buffer_actions = []
        self.buffer_logprobs = []
        self.buffer_rewards = []
        self.buffer_is_terminals = []

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0)
            action, action_logprob, _ = self.policy_old.act(state)
        
        return action, action_logprob

    def store_transition(self, state, action, logprob, reward, done):
        self.buffer_states.append(state)
        self.buffer_actions.append(action)
        self.buffer_logprobs.append(logprob)
        self.buffer_rewards.append(reward)
        self.buffer_is_terminals.append(done)

    def update(self):
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer_rewards), reversed(self.buffer_is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32)
        if rewards.std() > 0:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        else:
            rewards = (rewards - rewards.mean())

        # Convert buffer to tensor
        old_states = torch.tensor(np.array(self.buffer_states), dtype=torch.float32)
        old_actions = torch.tensor(np.array(self.buffer_actions), dtype=torch.float32)
        old_logprobs = torch.tensor(np.array(self.buffer_logprobs), dtype=torch.float32)
        
        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            # Evaluating old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            
            # Match state_values tensor dimensions with rewards tensor
            state_values = torch.squeeze(state_values)
            
            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss
            advantages = rewards - state_values.detach()   
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages
            
            # Final loss of clipped objective PPO
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy
            
            # Take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Clear buffer
        self.clear_buffer()
        
    def clear_buffer(self):
        self.buffer_states = []
        self.buffer_actions = []
        self.buffer_logprobs = []
        self.buffer_rewards = []
        self.buffer_is_terminals = []
        
    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)
        
    def load(self, checkpoint_path):
        self.policy_old.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))


class AvellanedaStoikovAgent:
    """
    Heuristic Baseline Agent based on Avellaneda-Stoikov (2008).
    Uses analytical optimal spread and reservation price.
    """
    def __init__(self, gamma=0.1, sigma=2.0, T=1.0, k=1.5):
        self.gamma = gamma # Risk aversion
        self.sigma = sigma # Volatility
        self.T = T         # Closing time
        self.k = k         # Order arrival intensity parameter
        
        # Available spreads in the environment (must match mm_env.py)
        self.available_spreads = np.array([0.01, 0.05, 0.10, 0.25, 0.50])

    def get_action(self, state):
        # State: [Inventory, Mid-Price, Time-to-Close, Rolling Volatility]
        inventory = state[0]
        mid_price = state[1]
        time_to_close = state[2]
        
        # Avoid division by zero or log domain errors
        if time_to_close <= 0:
            time_to_close = 0.0001
            
        # 1. Reservation Price: r = s - q * gamma * sigma^2 * (T - t)
        reservation_price = mid_price - inventory * self.gamma * (self.sigma**2) * time_to_close
        
        # 2. Optimal Half-Spread: delta = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/k)
        # Note: This is a simplified version.
        # We approximate the "ideal" spread around the reservation price.
        
        # Let's calculate the 'ideal' symmetric spread required for the agent to be indifferent
        # The AS formula for optimal spread (symmetric around reservation price)
        # optimal_spread = gamma * (self.sigma**2) * time_to_close + (2/self.gamma) * np.log(1 + self.gamma/self.k)
        
        # However, we need to map this to the discrete action space.
        # The agent sets Bid = r - optimal_spread/2, Ask = r + optimal_spread/2
        # But our environment forces Quote = Mid +/- ChosenSpread.
        
        # So we want to choose the action that aligns best with the AS logic.
        # AS logic: skew quotes based on inventory.
        # If inventory is positive (long), we want to sell -> Lower Ask, Lower Bid (skew down).
        # Effectively, we want to clear inventory.
        
        # Since we only control the SPREAD width in this environment (centered on Mid),
        # we can't fully implement AS which requires shifting the center (Reservation Price).
        # We have to approximate:
        # If we have high inventory, we want to execute a sell.
        # In a "symmetric spread only" environment, we can't skew the prices independently.
        # We can only change the spread width.
        
        # Strategy adaptation for Symmetric Environment:
        # If |Inventory| is high -> We want to attract execution on the offsetting side.
        # Since we can't lower just the ask, we might widen/tighten based on volatility.
        # But typically, AS in a fixed-mid environment is hard.
        # Let's assume the baseline just tries to match the optimal spread width calculated by AS.
        
        optimal_half_spread = (self.gamma * (self.sigma**2) * time_to_close + (2/self.gamma) * np.log(1 + self.gamma/self.k)) / 2
        
        # Find closest discrete spread action
        # Actions: 0..4 corresponding to available_spreads
        action = (np.abs(self.available_spreads - optimal_half_spread)).argmin()
        
        return action

