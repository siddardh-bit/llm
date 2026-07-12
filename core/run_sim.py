import argparse
import os
import numpy as np
from gridpulse.core.grid_env import GridPulseEnv

def run_episode(manager_mode="deterministic", india_mode=False, run_day=False):
    # Set env config
    env_config = {
        "manager_mode": manager_mode,
        "india_mode": india_mode,
        "phase": "D"  # full feature mode
    }
    
    # Instantiate environment
    env = GridPulseEnv(env_config=env_config)
    obs, infos = env.reset()
    
    total_steps = 24 if run_day else 24
    total_reward = 0.0
    
    print("=" * 70)
    print(f"Running GridPulse 24h Simulation Episode")
    print(f"Manager Mode: {manager_mode} | India Mode: {india_mode}")
    print("=" * 70)
    print(f"{'Hour':<6} | {'Congested Lines':<18} | {'Min Voltage (pu)':<16} | {'Avg Tariff':<10} | {'MW Shed':<8}")
    print("-" * 70)
    
    # Dummy policy: simple heuristic pricing ( tariff proportional to sensitivity * target )
    # This acts as our worker policy when not loading a checkpoint, which is perfect for smoke tests!
    # If target is >0, raise multiplier.
    for step in range(total_steps):
        actions = {}
        for agent in env.agents:
            z_idx = env.agents.index(agent)
            target = env.target_reductions[z_idx]
            # Pricing heuristic: multiplier = 1.0 + 2.0 * (target / max_load)
            max_load = env.zone_base_loads[z_idx]
            m = 1.0 + 2.0 * (target / max(1.0, max_load))
            
            # Clip based on India mode
            limit = 1.2 if india_mode else 3.0
            m = np.clip(m, 1.0, limit)
            actions[agent] = np.array([m], dtype=np.float32)
            
        obs, rewards, terminations, truncations, infos = env.step(actions)
        
        # Calculate sum of rewards
        step_reward = sum(rewards.values()) / 8.0
        total_reward += step_reward
        
        # Check congestion status
        congested = infos["zone_1"].get("congested_lines", [])
        congested_str = ", ".join([f"L{c['line_id']}({c['loading']:.1f}%)" for c in congested]) if congested else "None"
        min_v = infos["zone_1"].get("min_voltage", 1.0)
        mean_m = env.metrics["mean_tariff_multiplier"]
        
        print(f"Hour {step:02d} | {congested_str:<18} | {min_v:<16.3f} | {mean_m:<10.2f} | {env.metrics['mw_shed']:.2f}")
        
    print("=" * 70)
    print("Episode Complete. Final Metrics:")
    print("=" * 70)
    print(f"Events Detected:           {env.metrics['events_detected']}")
    print(f"Events Cleared by Pricing: {env.metrics['events_cleared_by_pricing']}")
    print(f"Forced MW Shed:            {env.metrics['mw_shed']:.2f} MW")
    print(f"Generation Cost:           Rs. {env.metrics['generation_cost']:,.2f}")
    print(f"Total OPF Cost (VoLL):     Rs. {env.metrics['total_opf_cost']:,.2f}")
    print(f"Mean Tariff Multiplier:    {env.metrics['mean_tariff_multiplier']:.2f}x")
    print(f"Minimum Voltage:           {env.metrics['min_voltage_pu']:.3f} p.u.")
    print(f"Total Cumulative Reward:   {total_reward:.2f}")
    print("=" * 70)
    
    # Print comparison metrics table in Markdown format as requested
    print("\n### RESEARCH METRICS COMPARISON TABLE")
    print("| Metric | Value | Note |")
    print("| :--- | :--- | :--- |")
    print(f"| Congestion Events Detected | {env.metrics['events_detected']} | Total lines exceeding 95% |")
    print(f"| Pricing-Cleared Events | {env.metrics['events_cleared_by_pricing']} | Cleared via demand elasticity |")
    print(f"| Total Load Curtailment | {env.metrics['mw_shed']:.2f} MW | Curtailment under VoLL |")
    print(f"| Net Generation Cost | Rs. {env.metrics['generation_cost']:,.2f} | Production cost |")
    print(f"| Grid Reliability Cost | Rs. {env.metrics['total_opf_cost']:,.2f} | Generation + VoLL curtailment |")
    print(f"| Mean Tariff Multiplier | {env.metrics['mean_tariff_multiplier']:.2f}x | Dynamic pricing response |")
    print(f"| Minimum Voltage | {env.metrics['min_voltage_pu']:.3f} pu | Grid stability indicator |")
    print("=" * 70)
    
    return env.metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", action="store_true", help="Run a full 24-step day cycle")
    parser.add_argument("--manager-mode", type=str, default="deterministic", choices=["deterministic", "llm_advised", "llm"])
    parser.add_argument("--india-mode", action="store_true", help="Enable India pricing cap (1.2x)")
    parser.add_argument("--replay", action="store_true", help="Enable AI response replay from cache")
    args = parser.parse_args()
    
    # Enable environment variables for offline mode if needed
    # (By default if ANTHROPIC_API_KEY is not set it goes offline anyway)
    
    run_episode(
        manager_mode=args.manager_mode,
        india_mode=args.india_mode,
        run_day=args.day
    )
