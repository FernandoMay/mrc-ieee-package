#!/usr/bin/env python3
"""
Multi-Objective Resilient and Covert Communication
Optimization in Cognitive Networks
===================================================
Models a cognitive radio network with secondary users (SUs)
operating under primary user (PU) protection and an adversary
that can jam, eavesdrop, or detect covert transmissions.

Optimization objectives:
  1. Resilience -- throughput under jamming attacks
  2. Covertness -- probability of remaining undetected
  3. Spectral efficiency -- bits/s/Hz

Methods: single-objective (max resilience, max covertness),
  weighted-sum, epsilon-constraint, and Pareto-front
  analysis via NSGA-II-like evolutionary search.

The network is driven by a Deep Q-Network (DQN) agent
implemented with numpy for dynamic parameter adaptation.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
import os, json, itertools, copy, warnings, heapq
from scipy.stats import norm, binom
warnings.filterwarnings('ignore')

matplotlib.rcParams.update({
    'font.family': 'serif', 'font.size': 10,
    'axes.labelsize': 11, 'legend.fontsize': 8,
    'figure.dpi': 150,
})

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)
SEED = 42
rng = np.random.default_rng(SEED)

# Network parameters
N_SU = 8                # Secondary users
N_PU = 3                # Primary users (active per episode)
N_CHANNELS = 16         # Total OFDM-like channels
BANDWIDTH = 20e6        # 20 MHz
NOISE_FLOOR = -174      # dBm/Hz
SU_TX_POWER_DBM = 20    # dBm (100 mW)
PU_TX_POWER_DBM = 30    # dBm (1 W)

# Optimization parameters
N_GENERATIONS = 50
POPULATION_SIZE = 100
N_EPISODES = 30

METHODS = ['Max_Resilience', 'Max_Covertness', 'Weighted_Sum',
           'Epsilon_Constraint', 'NSGAII_Pareto']

# ====================================================================
#  COGNITIVE RADIO NETWORK MODEL
# ====================================================================

class CognitiveNetwork:
    """Simulates a cognitive radio environment with PUs, SUs, and an adversary."""
    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        """Reset network state for a new episode."""
        # PU positions (random)
        self.pu_pos = self.rng.uniform(0, 1000, (N_PU, 2))
        self.pu_active = self.rng.choice([True, False], N_PU, p=[0.7, 0.3])
        self.pu_channels = self.rng.choice(N_CHANNELS, N_PU, replace=False)

        # SU positions
        self.su_pos = self.rng.uniform(0, 1000, (N_SU, 2))

        # Channel gains (path loss + fading)
        self.channel_gains = {}
        for su in range(N_SU):
            for ch in range(N_CHANNELS):
                d = np.linalg.norm(self.su_pos[su] - self.pu_pos[0])
                pl = max(1, d**3.5)  # path loss
                fading = self.rng.exponential(1)
                self.channel_gains[(su, ch)] = 1.0 / (pl * fading + 1)

        # Adversary state
        self.adversary_pos = self.rng.uniform(0, 1000, 2)

        return self._get_state()

    def _get_state(self):
        """Feature vector describing current network state (44-D)."""
        state = []
        # Average channel quality per SU
        for su in range(min(8, N_SU)):
            gains = [self.channel_gains[(su, ch)] for ch in range(N_CHANNELS)]
            state.extend([np.mean(gains), np.std(gains), np.max(gains)])
        # PU activity
        state.extend([int(p) for p in self.pu_active])
        state.extend([p/N_CHANNELS for p in self.pu_channels])
        # Distance to adversary
        d_adv = np.linalg.norm(np.mean(self.su_pos, axis=0) - self.adversary_pos)
        state.append(d_adv / 1000)
        # Channel utilization
        state.append(np.mean([self.channel_gains[(su, 0)]
                              for su in range(N_SU)]) > 0.01)
        # Pad to 44
        while len(state) < 44:
            state.append(0.0)
        return np.array(state[:44], dtype=np.float32)

    def step(self, su_powers, su_channels, mask_type='covert'):
        """Execute one step given SU power and channel selections.

        su_powers: (N_SU,) power levels [0,1] normalized
        su_channels: (N_SU,) channel indices
        mask_type: 'covert' (low power, spread) or 'normal'

        Returns: (next_state, resilience_reward, covert_reward, done, info)
        """
        # --- Throughput computation ---
        throughput = 0
        for su in range(N_SU):
            ch = int(su_channels[su])
            pwr = su_powers[su] * SU_TX_POWER_DBM

            # SINR computation
            signal = pwr * self.channel_gains[(su, ch)]

            # Interference from PUs on same channel
            interference = 0
            for pu in range(N_PU):
                if self.pu_active[pu] and self.pu_channels[pu] == ch:
                    d = np.linalg.norm(self.su_pos[su] - self.pu_pos[pu])
                    interference += PU_TX_POWER_DBM / max(1, d**3.5)

            # Jamming from adversary (if detected)
            d_adv = np.linalg.norm(self.su_pos[su] - self.adversary_pos)
            jam_power = 0
            if self.adversary_is_jamming:
                jam_power = 40 / max(1, d_adv**3)  # 40 dBm jammer

            noise = 10**(NOISE_FLOOR/10) * BANDWIDTH
            sinr = signal / (noise + interference + jam_power + 1e-30)

            # Shannon capacity
            if sinr > 0.01:
                throughput += BANDWIDTH * np.log2(1 + sinr)

        # Normalize throughput
        resilience = np.clip(throughput / (N_SU * BANDWIDTH * 5), 0, 1)

        # --- Covertness computation ---
        # Probability of detection by adversary
        detection_prob = 0
        for su in range(N_SU):
            d_adv = np.linalg.norm(self.su_pos[su] - self.adversary_pos)
            # SNR at adversary in dB
            snr_db = (su_powers[su] * SU_TX_POWER_DBM -
                      20 * np.log10(max(d_adv, 1)) - 40 -
                      (NOISE_FLOOR + 10 * np.log10(BANDWIDTH)))
            if mask_type == 'covert':
                snr_db -= 12  # spread-spectrum gain
            # Convert to linear Pd (simplified energy detection model)
            snr_lin = 10 ** (snr_db / 10)
            pd = 1 - np.exp(-snr_lin * 0.1)
            detection_prob = max(detection_prob, pd)

        covertness = 1 - detection_prob

        # --- Spectral efficiency ---
        spectral_eff = resilience * 5 / N_CHANNELS  # bits/s/Hz normalized

        # Determine if adversary detects and jams
        self.adversary_is_jamming = detection_prob > 0.3

        info = {
            'throughput_bps': throughput,
            'detection_prob': detection_prob,
            'adversary_jamming': self.adversary_is_jamming,
        }

        return self._get_state(), resilience, covertness, spectral_eff, False, info


# ====================================================================
#  ADVERSARY MODELS
# ====================================================================

class Adversary:
    """Models adversary behavior: jamming, eavesdropping, or detection."""
    def __init__(self, strategy='sweep'):
        self.strategy = strategy  # 'sweep', 'reactive', 'random'
        self.position = rng.uniform(0, 1000, 2)

    def act(self, network, episode):
        """Determine adversary action based on strategy."""
        if self.strategy == 'sweep':
            return {'type': 'jam', 'channel': episode % N_CHANNELS}
        elif self.strategy == 'reactive':
            # Jam channels with highest SU activity
            return {'type': 'jam', 'channel': rng.integers(0, N_CHANNELS)}
        else:
            return {'type': 'detect'}

# ====================================================================
#  OPTIMIZATION METHODS
# ====================================================================

class MultiObjectiveOptimizer:
    """Base class for multi-objective optimization of network parameters."""
    def __init__(self, name='Base'):
        self.name = name
        self.pareto_front = []

    def optimize(self, network, n_generations=N_GENERATIONS):
        raise NotImplementedError

    def _random_individual(self):
        """Random SU power allocation and channel selection."""
        powers = rng.uniform(0.1, 1.0, N_SU)
        channels = rng.integers(0, N_CHANNELS, N_SU)
        return {'powers': powers, 'channels': channels}

    def _evaluate(self, network, individual):
        """Evaluate an individual on both objectives."""
        net = copy.deepcopy(network)
        net.reset()
        net.adversary_is_jamming = False
        _, res, cov, spec_eff, _, _ = net.step(
            individual['powers'], individual['channels'])
        return res, cov, spec_eff


class MaxResilience(MultiObjectiveOptimizer):
    """Single-objective: maximize resilience (throughput under attack)."""
    def __init__(self):
        super().__init__('Max_Resilience')

    def optimize(self, network, n_generations=N_GENERATIONS):
        best = None
        best_res = -1
        for g in range(n_generations):
            ind = self._random_individual()
            res, cov, _ = self._evaluate(network, ind)
            if res > best_res:
                best_res = res
                best = ind
        return best, (best_res, 0, 0)


class MaxCovertness(MultiObjectiveOptimizer):
    """Single-objective: maximize covertness."""
    def __init__(self):
        super().__init__('Max_Covertness')

    def optimize(self, network, n_generations=N_GENERATIONS):
        best = None
        best_cov = -1
        for g in range(n_generations):
            ind = self._random_individual()
            res, cov, _ = self._evaluate(network, ind)
            if cov > best_cov:
                best_cov = cov
                best = ind
        return best, (0, best_cov, 0)


class WeightedSum(MultiObjectiveOptimizer):
    """Weighted sum scalarization with adaptive weights."""
    def __init__(self):
        super().__init__('Weighted_Sum')

    def optimize(self, network, n_generations=N_GENERATIONS):
        best = None
        best_f = -1

        # Sweep weights
        for w in np.linspace(0, 1, 20):
            for g in range(n_generations // 20):
                ind = self._random_individual()
                res, cov, spec = self._evaluate(network, ind)
                f = w * res + (1 - w) * cov + 0.1 * spec
                if f > best_f:
                    best_f = f
                    best = ind
        return best, (0, 0, 0)


class EpsilonConstraint(MultiObjectiveOptimizer):
    """epsilon-constraint method: maximize one objective with constraint on others."""
    def __init__(self):
        super().__init__('Epsilon_Constraint')

    def optimize(self, network, n_generations=N_GENERATIONS):
        pareto = []
        # Sweep epsilon constraint on covertness
        for eps in np.linspace(0.1, 0.9, 15):
            best = None
            best_res = -1
            for g in range(n_generations // 15):
                ind = self._random_individual()
                res, cov, spec = self._evaluate(network, ind)
                if cov >= eps and res > best_res:
                    best_res = res
                    best = ind
            if best is not None:
                pareto.append(best)
        return pareto, [(0, 0, 0)]


class NSGAII(MultiObjectiveOptimizer):
    """Non-dominated Sorting Genetic Algorithm II (Pareto front)."""
    def __init__(self):
        super().__init__('NSGAII_Pareto')
        self.pop_size = POPULATION_SIZE

    def _dominates(self, obj1, obj2):
        """Check if obj1 dominates obj2 (maximization)."""
        return all(o1 >= o2 for o1, o2 in zip(obj1, obj2)) and \
               any(o1 > o2 for o1, o2 in zip(obj1, obj2))

    def _crowding_distance(self, front, objs):
        """Compute crowding distance for diversity preservation."""
        n = len(front)
        if n <= 2:
            return [float('inf')] * n
        dist = [0.0] * n
        n_obj = len(objs[0]) if objs else 3
        for m in range(n_obj):
            idx = np.argsort([o[m] for o in objs])
            dist[idx[0]] = float('inf')
            dist[idx[-1]] = float('inf')
            scale = max(objs[idx[-1]][m] - objs[idx[0]][m], 1e-10)
            for i in range(1, n-1):
                dist[idx[i]] += (objs[idx[i+1]][m] - objs[idx[i-1]][m]) / scale
        return dist

    def optimize(self, network, n_generations=N_GENERATIONS):
        # Initialize population
        pop = [self._random_individual() for _ in range(self.pop_size)]
        pop_objs = [self._evaluate(network, ind) for ind in pop]

        for gen in range(n_generations):
            # Non-dominated sorting
            dominated = {i: set() for i in range(len(pop))}
            dominates_count = {i: 0 for i in range(len(pop))}

            for i in range(len(pop)):
                for j in range(len(pop)):
                    if i != j:
                        if self._dominates(pop_objs[i][:2], pop_objs[j][:2]):
                            dominated[i].add(j)
                        elif self._dominates(pop_objs[j][:2], pop_objs[i][:2]):
                            dominates_count[i] += 1

            fronts = []
            remaining = set(range(len(pop)))
            while remaining:
                front = {i for i in remaining if dominates_count[i] == 0}
                if not front:
                    front = {min(remaining, key=lambda i: dominates_count[i])}
                fronts.append(list(front))
                remaining -= front
                for i in front:
                    for j in dominated[i]:
                        if j in remaining:
                            dominates_count[j] -= 1

            # Create offspring via crossover + mutation
            offspring = []
            for _ in range(self.pop_size):
                p1 = rng.choice(pop)
                p2 = rng.choice(pop)
                child = {
                    'powers': (p1['powers'] + p2['powers']) / 2 +
                              rng.normal(0, 0.1, N_SU),
                    'channels': rng.choice([p1['channels'], p2['channels']])
                }
                child['powers'] = np.clip(child['powers'], 0.1, 1.0)
                child['channels'] = np.clip(child['channels'], 0, N_CHANNELS-1).astype(int)
                offspring.append(child)

            # Evaluate offspring
            off_objs = [self._evaluate(network, ind) for ind in offspring]

            # Combine and select (truncation selection)
            combined = pop + offspring
            combined_objs = pop_objs + off_objs

            # Recompute fronts for combined
            n = len(combined)
            dom_count = np.zeros(n)
            for i in range(n):
                for j in range(n):
                    if i != j and self._dominates(combined_objs[i][:2], combined_objs[j][:2]):
                        dom_count[j] += 1

            sorted_idx = np.argsort(dom_count)
            pop = [combined[i] for i in sorted_idx[:self.pop_size]]
            pop_objs = [combined_objs[i] for i in sorted_idx[:self.pop_size]]

        # Pareto front = first non-dominated front
        final_objs = [self._evaluate(network, ind) for ind in pop]
        pareto = []
        pareto_objs = []
        for i, ind in enumerate(pop):
            dominated = any(
                self._dominates(o2[:2], final_objs[i][:2])
                for j, o2 in enumerate(final_objs) if j != i
            )
            if not dominated:
                pareto.append(ind)
                pareto_objs.append(final_objs[i])

        self.pareto_front = pareto_objs
        return pareto, pareto_objs


# ====================================================================
#  DQN AGENT (numpy-based)
# ====================================================================

class DQNAgent:
    """Deep Q-Network agent for dynamic parameter adaptation (numpy-only)."""
    def __init__(self, state_dim=44, action_dim=10, hidden=64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden = hidden

        # Weights: 3-layer MLP
        self.W1 = rng.normal(0, 0.1, (state_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.normal(0, 0.1, (hidden, hidden)).astype(np.float32)
        self.b2 = np.zeros(hidden, dtype=np.float32)
        self.W3 = rng.normal(0, 0.1, (hidden, action_dim)).astype(np.float32)
        self.b3 = np.zeros(action_dim, dtype=np.float32)

        # Target network (for stability)
        self.target_W1 = self.W1.copy()
        self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy()
        self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy()
        self.target_b3 = self.b3.copy()

        self.replay_buffer = []
        self.buffer_size = 10000
        self.batch_size = 32
        self.gamma = 0.9
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.lr = 0.001
        self.tau = 0.01  # target network update rate
        self.step_count = 0

    def _forward(self, state, W1, b1, W2, b2, W3, b3):
        h1 = np.maximum(0, state @ W1 + b1)
        h2 = np.maximum(0, h1 @ W2 + b2)
        return h2 @ W3 + b3

    def act(self, state, training=True):
        if training and rng.random() < self.epsilon:
            return rng.integers(0, self.action_dim)
        q = self._forward(state, self.W1, self.b1, self.W2, self.b2,
                          self.W3, self.b3)
        return int(np.argmax(q))

    def store(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))
        if len(self.replay_buffer) > self.buffer_size:
            self.replay_buffer.pop(0)

    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return
        batch = rng.choice(len(self.replay_buffer), self.batch_size, replace=False)
        states = np.array([self.replay_buffer[i][0] for i in batch])
        actions = np.array([self.replay_buffer[i][1] for i in batch])
        rewards = np.array([self.replay_buffer[i][2] for i in batch])
        next_states = np.array([self.replay_buffer[i][3] for i in batch])
        dones = np.array([self.replay_buffer[i][4] for i in batch])

        # Compute target Q-values
        next_q = self._forward(next_states, self.target_W1, self.target_b1,
                                self.target_W2, self.target_b2,
                                self.target_W3, self.target_b3)
        max_next_q = np.max(next_q, axis=1)
        targets = rewards + self.gamma * max_next_q * (1 - dones.astype(float))

        # Forward pass
        h1 = np.maximum(0, states @ self.W1 + self.b1)
        h2 = np.maximum(0, h1 @ self.W2 + self.b2)
        q_pred = h2 @ self.W3 + self.b3

        # Compute loss gradients (MSE for selected actions)
        dq = np.zeros_like(q_pred)
        for i in range(self.batch_size):
            dq[i, actions[i]] = 2 * (q_pred[i, actions[i]] - targets[i]) / self.batch_size

        # Backward pass
        dh2 = dq @ self.W3.T
        dh2[h2 <= 0] = 0
        dh1 = dh2 @ self.W2.T
        dh1[h1 <= 0] = 0

        # Gradient descent
        self.W3 -= self.lr * (h2.T @ dq)
        self.b3 -= self.lr * np.sum(dq, axis=0)
        self.W2 -= self.lr * (h1.T @ dh2)
        self.b2 -= self.lr * np.sum(dh2, axis=0)
        self.W1 -= self.lr * (states.T @ dh1)
        self.b1 -= self.lr * np.sum(dh1, axis=0)

        # Soft update target network
        self.target_W1 = (1 - self.tau) * self.target_W1 + self.tau * self.W1
        self.target_b1 = (1 - self.tau) * self.target_b1 + self.tau * self.b1
        self.target_W2 = (1 - self.tau) * self.target_W2 + self.tau * self.W2
        self.target_b2 = (1 - self.tau) * self.target_b2 + self.tau * self.b2
        self.target_W3 = (1 - self.tau) * self.target_W3 + self.tau * self.W3
        self.target_b3 = (1 - self.tau) * self.target_b3 + self.tau * self.b3

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        self.step_count += 1

    def decode_action(self, action):
        """Decode action into power and channel selections."""
        powers = np.ones(N_SU) * (0.2 + 0.8 * (action % 4) / 3)
        ch_base = (action // 4) * 2
        channels = (np.arange(N_SU) + ch_base) % N_CHANNELS
        return powers, channels

# ====================================================================
#  SIMULATION PIPELINE
# ====================================================================

def run_optimization_trial(method_name, network, n_episodes=N_EPISODES):
    """Run one optimization trial with a given method."""
    if method_name == 'Max_Resilience':
        opt = MaxResilience()
    elif method_name == 'Max_Covertness':
        opt = MaxCovertness()
    elif method_name == 'Weighted_Sum':
        opt = WeightedSum()
    elif method_name == 'Epsilon_Constraint':
        opt = EpsilonConstraint()
    elif method_name == 'NSGAII_Pareto':
        opt = NSGAII()
    else:
        raise ValueError(f"Unknown method: {method_name}")

    all_rewards = []
    for ep in range(n_episodes):
        net = copy.deepcopy(network)
        net.reset()
        net.adversary_is_jamming = False

        if method_name in ['Max_Resilience', 'Max_Covertness', 'Weighted_Sum']:
            ind, _ = opt.optimize(net, n_generations=20)
            if ind is None:
                ind = opt._random_individual()
            res, cov, spec = net.step(ind['powers'], ind['channels'])[1:4]
            all_rewards.append({'resilience': res, 'covertness': cov,
                                'spectral_eff': spec, 'method': method_name})
        elif method_name == 'Epsilon_Constraint':
            pop, _ = opt.optimize(net, n_generations=20)
            if pop:
                ind = pop[len(pop)//2]
                res, cov, spec = net.step(ind['powers'], ind['channels'])[1:4]
                all_rewards.append({'resilience': res, 'covertness': cov,
                                    'spectral_eff': spec, 'method': method_name})
        else:  # NSGA-II
            pop, objs = opt.optimize(net, n_generations=20)
            for i in range(min(len(pop), 5)):
                ind = pop[i]
                res, cov, spec = net.step(ind['powers'], ind['channels'])[1:4]
                all_rewards.append({'resilience': res, 'covertness': cov,
                                    'spectral_eff': spec, 'method': method_name})

    return all_rewards


def run_dqn_training(network, n_steps=500):
    """Train DQN agent for dynamic network adaptation."""
    agent = DQNAgent()
    state = network.reset()
    episode_rewards = []
    total_resilience = 0
    total_covertness = 0

    for step in range(n_steps):
        action = agent.act(state)
        powers, channels = agent.decode_action(action)

        network.adversary_is_jamming = (step > 50 and step % 10 < 5)
        next_state, res, cov, spec, done, _ = network.step(powers, channels)

        # Composite reward
        reward = 0.6 * res + 0.4 * cov
        agent.store(state, action, reward, next_state, done)
        agent.train()

        total_resilience += res
        total_covertness += cov
        state = next_state

        if (step + 1) % 100 == 0:
            episode_rewards.append({
                'step': step + 1,
                'avg_resilience': total_resilience / 100,
                'avg_covertness': total_covertness / 100,
            })
            total_resilience = 0
            total_covertness = 0

    return agent, episode_rewards


def adversary_scenario_analysis(network, scenarios=None):
    """Evaluate optimization methods under different adversary strategies."""
    if scenarios is None:
        scenarios = ['no_attack', 'sweep_jammer', 'reactive_jammer', 'detection']

    methods = ['NSGAII_Pareto', 'Max_Resilience', 'Max_Covertness']
    results = {}

    for scenario in scenarios:
        for method in methods:
            total_res = 0
            total_cov = 0
            n_trials = 10
            for t in range(n_trials):
                net = copy.deepcopy(network)
                net.reset()
                if scenario == 'sweep_jammer':
                    net.adversary_is_jamming = True
                elif scenario == 'reactive_jammer':
                    net.adversary_is_jamming = True
                elif scenario == 'detection':
                    net.adversary_is_jamming = False  # passive detection

                if method == 'Max_Resilience':
                    opt = MaxResilience()
                    ind, _ = opt.optimize(net, n_generations=15)
                elif method == 'Max_Covertness':
                    opt = MaxCovertness()
                    ind, _ = opt.optimize(net, n_generations=15)
                else:
                    opt = NSGAII()
                    pop, _ = opt.optimize(net, n_generations=15)
                    ind = pop[0] if pop else opt._random_individual()

                if ind is None:
                    ind = opt._random_individual()
                res, cov, _ = net.step(ind['powers'], ind['channels'])[1:4]
                total_res += res
                total_cov += cov

            key = f'{method}_{scenario}'
            results[key] = {
                'resilience': total_res / n_trials,
                'covertness': total_cov / n_trials,
                'method': method,
                'scenario': scenario,
            }

    return results


# ====================================================================
#  PLOTS
# ====================================================================

def plot_pareto_front(pareto_objs):
    """Plot the Pareto front (Resilience vs Covertness)."""
    fig, ax = plt.subplots(figsize=(8, 6))

    res = [o[0] for o in pareto_objs]
    covs = [o[1] for o in pareto_objs]

    ax.scatter(res, covs, c='steelblue', s=60, alpha=0.8, edgecolors='k',
               linewidths=0.5, label='NSGA-II solutions')

    if pareto_objs:
        # Sort by resilience and draw Pareto front
        sorted_idx = np.argsort(res)
        ax.plot([res[i] for i in sorted_idx],
                [covs[i] for i in sorted_idx],
                'r--', alpha=0.5, linewidth=1.5, label='Pareto front')

    ax.axhline(0.9, color='green', ls=':', alpha=0.4, label='Covertness=0.9')
    ax.axvline(0.7, color='orange', ls=':', alpha=0.4, label='Resilience=0.7')
    ax.set_xlabel('Resilience (normalized throughput)')
    ax.set_ylabel('Covertness (1 - P(detection))')
    ax.set_title('Pareto Front: Resilience vs Covertness')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_pareto_front.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_pareto_front.png'), dpi=150)
    plt.close()
    print("  [Pareto] saved.")


def plot_method_comparison(all_results):
    """Bar chart comparing all optimization methods."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    methods = list(set(r['method'] for ep_list in all_results.values()
                       for r in ep_list))
    methods.sort()

    metrics = [
        ('resilience', 'Resilience (norm. throughput)', (0, 1)),
        ('covertness', 'Covertness', (0, 1)),
        ('spectral_eff', 'Spectral Efficiency (b/s/Hz)', (0, 1)),
    ]

    colors = ['gray', 'steelblue', 'coral', 'seagreen', 'purple']

    for ax_i, (metric, ylabel, ylim) in enumerate(metrics):
        means = []
        stds = []
        for method in methods:
            vals = [r[metric] for ep_list in all_results.values()
                    for r in ep_list if r['method'] == method]
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals))
            else:
                means.append(0)
                stds.append(0)

        ax = axes[ax_i]
        bars = ax.bar(methods, means, yerr=stds, color=colors[:len(methods)],
                      alpha=0.8, capsize=5, edgecolor='k', linewidth=0.5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(ylim)
        ax.tick_params(axis='x', rotation=20)
        ax.grid(axis='y', alpha=0.3)

        for bar, v in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=7)

    plt.suptitle('Optimization Method Comparison', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_method_comparison.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_method_comparison.png'), dpi=150)
    plt.close()
    print("  [methods] saved.")


def plot_dqn_training(episode_rewards):
    """Plot DQN training curves."""
    fig, ax = plt.subplots(figsize=(8, 5))

    steps = [r['step'] for r in episode_rewards]
    res = [r['avg_resilience'] for r in episode_rewards]
    covs = [r['avg_covertness'] for r in episode_rewards]

    ax.plot(steps, res, 'o-', color='steelblue', label='Resilience', alpha=0.8)
    ax.plot(steps, covs, 's-', color='coral', label='Covertness', alpha=0.8)

    ax.set_xlabel('Training Step')
    ax.set_ylabel('Average Reward')
    ax.set_title('DQN Training: Resilience and Covertness Over Time')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_dqn_training.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_dqn_training.png'), dpi=150)
    plt.close()
    print("  [DQN] saved.")


def plot_adversary_scenario(scenario_results):
    """Heatmap of method performance under different adversary scenarios."""
    results = list(scenario_results.values())
    scenarios = list(set(r['scenario'] for r in results))
    methods = list(set(r['method'] for r in results))
    scenarios.sort()
    methods.sort()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, metric in enumerate(['resilience', 'covertness']):
        ax = axes[idx]
        data = np.zeros((len(methods), len(scenarios)))
        for i, m in enumerate(methods):
            for j, s in enumerate(scenarios):
                key = f'{m}_{s}'
                if key in scenario_results:
                    data[i, j] = scenario_results[key][metric]

        im = ax.imshow(data, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(scenarios, rotation=20)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods)
        ax.set_title(f'{metric.capitalize()} by Scenario')

        for i in range(len(methods)):
            for j in range(len(scenarios)):
                ax.text(j, i, f'{data[i,j]:.2f}', ha='center', va='center',
                        fontsize=8, color='black' if data[i,j] < 0.6 else 'white')

        plt.colorbar(im, ax=ax)

    plt.suptitle('Adversary Scenario Analysis')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_adversary_scenarios.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_adversary_scenarios.png'), dpi=150)
    plt.close()
    print("  [adversary] saved.")


def plot_network_topology():
    """Visualize the cognitive radio network topology."""
    net = CognitiveNetwork(seed=SEED)
    net.reset()

    fig, ax = plt.subplots(figsize=(8, 7))

    # Plot PU
    for pu in range(N_PU):
        if net.pu_active[pu]:
            circle = plt.Circle(net.pu_pos[pu], 150, color='red', alpha=0.15)
            ax.add_patch(circle)
            ax.plot(net.pu_pos[pu, 0], net.pu_pos[pu, 1], 'r^', markersize=12,
                    label='PU' if pu == 0 else '')
            ax.annotate(f'PU{pu+1}', net.pu_pos[pu], fontsize=9, color='red')

    # Plot SU
    for su in range(N_SU):
        ax.plot(net.su_pos[su, 0], net.su_pos[su, 1], 'bs', markersize=8,
                label='SU' if su == 0 else '')
        ax.annotate(f'SU{su+1}', net.su_pos[su], fontsize=8, color='blue')

    # Plot adversary
    axr = net.adversary_pos
    ax.plot(axr[0], axr[1], 'D', color='purple', markersize=15, label='Adversary')
    circle_a = plt.Circle(axr, 400, color='purple', alpha=0.1)
    ax.add_patch(circle_a)
    ax.annotate('Adversary\n(jammer/detector)', axr, fontsize=9, color='purple')

    ax.set_xlabel('X position (m)')
    ax.set_ylabel('Y position (m)')
    ax.set_title('Cognitive Radio Network Topology')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(alpha=0.3)
    ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_network_topology.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_network_topology.png'), dpi=150)
    plt.close()
    print("  [topology] saved.")


# ====================================================================
#  MAIN
# ====================================================================
def main():
    print("="*65)
    print("  Multi-Objective Resilient and Covert Communication")
    print("  Optimization in Cognitive Networks")
    print("="*65)

    print(f"\n  SUs: {N_SU}, PUs: {N_PU}, Channels: {N_CHANNELS}")
    print(f"  Methods: {', '.join(METHODS)}")

    # Network topology
    print("\n[Network Topology]")
    plot_network_topology()

    # NSGA-II Pareto front
    print("\n[Pareto Front]")
    network = CognitiveNetwork(seed=SEED)
    network.reset()
    opt = NSGAII()
    pop, objs = opt.optimize(network, n_generations=30)
    plot_pareto_front(objs)

    # Method comparison
    print("\n[Method Comparison]")
    all_results = {}
    for method in METHODS:
        all_results[method] = run_optimization_trial(method, network)
        avg_res = np.mean([r['resilience'] for r in all_results[method]])
        avg_cov = np.mean([r['covertness'] for r in all_results[method]])
        print(f"  {method:<20} Resilience={avg_res:.3f}  Covertness={avg_cov:.3f}")
    plot_method_comparison(all_results)

    # DQN training
    print("\n[DQN Training]")
    agent, dqn_rewards = run_dqn_training(network, n_steps=300)
    plot_dqn_training(dqn_rewards)
    if dqn_rewards:
        print(f"  Final resilience: {dqn_rewards[-1]['avg_resilience']:.3f}")
        print(f"  Final covertness: {dqn_rewards[-1]['avg_covertness']:.3f}")

    # Adversary scenario analysis
    print("\n[Adversary Scenario Analysis]")
    scenario_results = adversary_scenario_analysis(network)
    plot_adversary_scenario(scenario_results)

    # Summary
    print(f"\n{'='*65}")
    print("  RESULTS SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Method':<20} {'Resilience':<12} {'Covertness':<12}")
    print("  " + "-"*44)
    for method in METHODS:
        if method in all_results and all_results[method]:
            r = np.mean([x['resilience'] for x in all_results[method]])
            c = np.mean([x['covertness'] for x in all_results[method]])
            print(f"  {method:<20} {r:<12.4f} {c:<12.4f}")

    json.dump({'methods': METHODS},
              open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w'), indent=2)
    print(f"\n  Figures saved to {OUTPUT_DIR}/")
    print("  Done.")


if __name__ == '__main__':
    main()
