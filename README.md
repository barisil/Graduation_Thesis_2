# Peak Performance vs. Training Stability in Reinforcement Learning

This repository contains the empirical study and source framework for comparing Value-Based and Policy-Gradient Reinforcement Learning (RL) methodologies, evaluated on the **LunarLander-v3** benchmark environment. 

The project investigates a critical trade-off in RL: value-based architectures frequently exhibit "policy collapse" during training despite achieving high peak performance, whereas policy-gradient methods provide lower variance and superior asymptotic stability across multi-seed executions.

## 📋 Project Overview & Core Findings

The study evaluates three prominent Reinforcement Learning algorithms across multiple random seeds, tracking metrics for both the **best-performing checkpoints** (Peak Performance) and the **final trained weights** (Final Stability):

1. **Deep Q-Network (DQN):** Achieves high absolute rewards but suffers from substantial variance and severe performance deterioration during late-stage training epochs.
2. **Double Deep Q-Network (DDQN):** Mitigates the overestimation bias of vanilla DQN. It delivers the most optimal and consistent peak reward capabilities while markedly lowering seed-to-seed variance.
3. **Proximal Policy Optimization (PPO):** Acts as the policy-gradient baseline. While its peak absolute reward might occasionally trail maximum DDQN runs, it consistently delivers the most stable, reliable, and predictable final policies across all training runs.

---

## 🛠️ Tech Stack & Implementation Details

* **Environment:** OpenAI Gym / Farama Foundation `LunarLander-v3`
* **Deep Learning & RL Frameworks:** Stable-Baselines3 (SB3), Stable-Baselines3 Zoo, PyTorch / TensorFlow
* **Data Processing & Analytics:** `pandas`, `numpy`, `scipy`
* **Visualization:** `matplotlib`, `seaborn` (tracking reward curves, epoch losses, and rollouts)

---

## 🔬 Experimental Methodology

To establish statistical significance and bypass typical baseline volatility in deep reinforcement learning, the evaluation framework applies strict multi-seed benchmarking rules:

* **Evaluation Dimensions:** Compares maximum episodic reward thresholds gathered from historical training iterations (Best Checkpoint) against evaluation metrics of the converged agent at step termination (Final Policy).
* **Environment Configuration:** Implemented on discrete LunarLander bounds to observe the stability profiles of value approximation vs. clipped surrogate policy objectives under identical trajectory constraints.
* **Metric Analysis:** Leverages variance indicators and mean trajectory yields across distinct evaluation blocks to isolate seed-dependent noise from actual algorithmic capabilities.

### 📊 Benchmark Metrics Summary (Conceptual)

| Algorithm | Peak Reward (Best Checkpoint) | Training Stability (Final Policy) | Risk of Policy Collapse |
| :--- | :---: | :---: | :---: |
| **DQN** | High | Low | **Very High** |
| **Double DQN (DDQN)** | **Very High** | Medium | Medium |
| **PPO** | High | **Very High** | **Very Low** |

---

## 📜 Academic Reference

This repository represents the complete practical workflow and computational analysis documented in the thesis project:
* **Title:** *Peak Performance vs. Training Stability: An Empirical Comparison of Value-Based and Policy-Gradient Reinforcement Learning on LunarLander*
* **Author:** Barış İl (ITU - Istanbul Technical University)
* **Supervisor:** Prof. Dr. Atabey Kaygun
* **Course:** MAT 4902
