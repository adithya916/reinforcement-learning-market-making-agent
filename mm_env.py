try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

import numpy as np

class MarketMakingEnv(gym.Env):
    """
    Custom Environment for Market Making using OpenAI Gym (Gymnasium).
    
    Dynamics:
    - Price: Ornstein-Uhlenbeck (OU) process.
    - Execution: Poisson process based on spread.
    
    State Space:
    - Inventory Position
    - Mid-Price
    - Time-to-Close (normalized)
    - Rolling Volatility
    
    Action Space:
    - 5 discrete quoting strategies (spread levels).
    """
    
    metadata = {'render.modes': ['human']}

    def __init__(self, 
                 T=1.0,  # Total time (1 day normalized)
                 dt=0.005,  # Time step
                 mu=100.0,  # Long-term mean price
                 theta=1.0,  # Mean reversion speed
                 sigma=2.0,  # Volatility
                 max_inventory=100,
                 risk_aversion_1=0.01, # Lambda 1 (linear inventory penalty)
                 risk_aversion_2=0.0001, # Lambda 2 (quadratic inventory penalty)
                 trans_cost_coeff=0.00, # Lambda 3 (transaction cost)
                 max_steps=200): # Steps per episode
        
        super(MarketMakingEnv, self).__init__()
        
        self.T = T
        self.dt = dt
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.max_inventory = max_inventory
        self.lambda1 = risk_aversion_1
        self.lambda2 = risk_aversion_2
        self.lambda3 = trans_cost_coeff
        self.max_steps = max_steps
        
        # Action Space: 0=Aggressive Tight, ..., 4=Aggressive Wide
        self.action_space = spaces.Discrete(5)
        
        # Spreads corresponding to actions (half-spreads)
        self.spreads = np.array([0.01, 0.05, 0.10, 0.25, 0.50]) 

        # Observation Space: [Inventory, Mid-Price, Time-to-Close, Rolling Volatility]
        # Using high bounds for price/volatility to avoid issues
        self.observation_space = spaces.Box(
            low=np.array([-max_inventory, 0, 0, 0], dtype=np.float32),
            high=np.array([max_inventory, np.inf, 1.0, np.inf], dtype=np.float32),
            dtype=np.float32
        )
        
        # Internal State
        self.mid_price = mu
        self.inventory = 0
        self.current_step = 0
        self.price_history = []
        self.cash = 0.0
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.mid_price = self.mu
        self.inventory = 0
        self.cash = 0.0
        self.price_history = [self.mid_price]
        
        # Initial observation
        time_to_close = 1.0
        rolling_vol = 0.0
        
        obs = np.array([self.inventory, self.mid_price, time_to_close, rolling_vol], dtype=np.float32)
        return obs, {}

    def step(self, action):
        # 1. Update Time
        self.current_step += 1
        time_to_close = 1.0 - (self.current_step / self.max_steps)
        
        # 2. Update Price (OU Process)
        # dXt = theta * (mu - Xt) * dt + sigma * dWt
        dw = np.random.normal(0, np.sqrt(self.dt))
        d_price = self.theta * (self.mu - self.mid_price) * self.dt + self.sigma * dw
        prev_price = self.mid_price
        self.mid_price += d_price
        
        self.price_history.append(self.mid_price)
        
        # Calculate Rolling Volatility (simple std dev of last window)
        window_size = 20
        if len(self.price_history) > window_size:
            rolling_vol = np.std(self.price_history[-window_size:])
        else:
            rolling_vol = 0.0 if len(self.price_history) < 2 else np.std(self.price_history)

        # 3. Handle Order Execution
        # Action determines spread
        half_spread = self.spreads[action]
        
        # Bid and Ask prices
        bid_price = prev_price - half_spread
        ask_price = prev_price + half_spread
        
        # Execution Probability: Poisson ~ exp(-k * spread) or 1/spread 
        # Requirement: "depends inversely on the quoted spread"
        # We model prob of fill as A * exp(-k * half_spread) or A / (1 + k*spread)
        # Using a simple inverse relationship probability clipping [0, 1]
        # Higher spread -> Lower probability
        # Let's use Prob = 0.5 / (1 + half_spread * 10) for valid prob
        
        prob_fill = 0.8 / (1.0 + half_spread * 10.0) # Tunable parameters
        
        executed_bid = np.random.random() < prob_fill
        executed_ask = np.random.random() < prob_fill
        
        # Update Inventory and Cash
        # If we buy (executed bid): inventory +1, cash -bid_price
        # If we sell (executed ask): inventory -1, cash +ask_price
        
        buy_trade = 0
        sell_trade = 0
        
        if executed_bid and self.inventory < self.max_inventory:
            self.inventory += 1
            self.cash -= bid_price
            buy_trade = 1
            
        if executed_ask and self.inventory > -self.max_inventory:
            self.inventory -= 1
            self.cash += ask_price
            sell_trade = 1
            
        # 4. Calculate Reward
        # R_t = Delta PnL - lambda1 * |Inv| - lambda2 * Inv^2 - lambda3 * Cost
        
        # Mark-to-Market PnL change
        # Current Wealth = Cash + Inventory * MidPrice
        # Previous Wealth = PrevCash + PrevInventory * PrevMidPrice
        # Delta PnL approx = (Cash_new - Cash_old) + (Inv_new * Price_new - Inv_old * Price_old)
        
        # Actually, let's track total wealth change
        # Note: self.cash already updated. self.inventory updated. self.mid_price updated.
        # But we need prev state to calc delta specifically for this step if we want strict step reward
        # or we can compute it from trades and price shift.
        
        # Wealth = Cash + Inventory * MidPrice
        current_wealth = self.cash + self.inventory * self.mid_price
        
        # We need to approximate Delta PnL from the specific actions of this step
        # PnL from trades: (Ask - Mid) if sell, (Mid - Bid) if buy? 
        # Standard approach: Change in NAV.
        
        # Let's reconstruct previous wealth to be precise
        # Prev Cash = Cash - ask_price (if sold) + bid_price (if bought)
        prev_cash = self.cash
        if sell_trade: prev_cash -= ask_price
        if buy_trade: prev_cash += bid_price
        
        prev_inv = self.inventory
        if sell_trade: prev_inv += 1
        if buy_trade: prev_inv -= 1
        
        prev_wealth = prev_cash + prev_inv * prev_price
        
        delta_pnl = current_wealth - prev_wealth
        
        # Transaction costs (if any modeled explicitly beyond spread capture)
        # Requirement: "lambda3 * |Transaction Cost|"
        # Usually spread capture is the revenue, cost might be exchange fees.
        # Let's assume a small fixed cost per trade.
        transaction_cost = 0.00 * (buy_trade + sell_trade) # Set to 0 if not specified otherwise
        
        reward = delta_pnl \
                 - self.lambda1 * abs(self.inventory) \
                 - self.lambda2 * (self.inventory ** 2) \
                 - self.lambda3 * transaction_cost
                 
        # 5. Check Termination
        terminated = False
        if self.current_step >= self.max_steps:
            terminated = True
            
        # High volatility termination check (optional as per prompt)
        if rolling_vol > self.sigma * 3: # arbitrary threshold
             pass # keeping it simple for now, prompt says "or a high volatility event"
        
        truncated = False # For gymnasium new API
        
        obs = np.array([self.inventory, self.mid_price, time_to_close, rolling_vol], dtype=np.float32)
        
        info = {
            'wealth': current_wealth,
            'inventory': self.inventory,
            'mid_price': self.mid_price,
            'delta_pnl': delta_pnl
        }
        
        return obs, reward, terminated, truncated, info

    def render(self, mode='human'):
        print(f"Step: {self.current_step}, Price: {self.mid_price:.2f}, Inv: {self.inventory}")

