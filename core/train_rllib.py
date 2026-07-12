import argparse
import os
import ray
import numpy as np
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from gridpulse.core.grid_env import GridPulseEnv

# Register the environment creator
def env_creator(config):
    return ParallelPettingZooEnv(GridPulseEnv(config))

register_env("gridpulse_env", env_creator)

def train_curriculum(quick=False, india_mode=False, checkpoint_dir="./checkpoints"):
    # Initialize Ray
    if not ray.is_initialized():
        ray.init(local_mode=True, ignore_reinit_error=True) # local_mode is extremely stable on Windows
        
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Get observation and action spaces
    dummy_env = GridPulseEnv()
    obs_space = dummy_env.observation_spaces["zone_1"]
    act_space = dummy_env.action_spaces["zone_1"]
    
    # Define phases and training iterations
    # In a full train, we train more. For a smoke train, we do 1 iteration per phase
    phases = ["A", "B", "C", "D"]
    if quick:
        phase_iters = {"A": 1, "B": 1, "C": 1, "D": 1}
    else:
        phase_iters = {"A": 10, "B": 10, "C": 10, "D": 20}
        
    checkpoint_path = None
    
    # Policies dictionary for shared policy PPO
    policies = {
        "shared_policy": (None, obs_space, act_space, {})
    }
    
    def policy_mapping_fn(agent_id, episode, worker, **kwargs):
        return "shared_policy"

    print("=" * 60)
    print(f"Starting GridPulse MAPPO Curriculum Training")
    print(f"Quick Mode: {quick} | India Mode: {india_mode}")
    print("=" * 60)
    
    for phase in phases:
        iters = phase_iters[phase]
        print(f"\n--- Starting Curriculum Phase {phase} ({iters} iterations) ---")
        
        # Configure env config for this phase
        env_config = {
            "phase": phase,
            "india_mode": india_mode,
            "manager_mode": "deterministic"
        }
        
        # RLlib PPO config
        config = (
            PPOConfig()
            .environment("gridpulse_env", env_config=env_config)
            .framework("torch")
            .rollouts(num_rollout_workers=0) # run in local worker to prevent multiprocess issues on Windows
            .multi_agent(
                policies=policies,
                policy_mapping_fn=policy_mapping_fn
            )
            .training(
                lr=3e-4,
                gamma=0.99,
                gae_lambda=0.95,
                clip_param=0.2,
                model={
                    "fcnet_hiddens": [256, 256],
                    "fcnet_activation": "tanh",
                }
            )
        )
        
        # Build the algorithm
        algo = config.build()
        
        # Load weights from previous checkpoint if available
        if checkpoint_path is not None:
            print(f"Restoring weights from previous phase checkpoint: {checkpoint_path}")
            algo.restore(checkpoint_path)
            
        # Training loop
        for i in range(iters):
            result = algo.train()
            print(
                f"Phase {phase} | Iteration {i+1}/{iters} | "
                f"Mean Reward: {result.get('episode_reward_mean', float('nan')):.2f} | "
                f"Episodes: {result.get('episodes_total', 0)}"
            )
            
        # Save checkpoint
        checkpoint_path = algo.save(checkpoint_dir)
        print(f"Phase {phase} complete. Checkpoint saved to: {checkpoint_path}")
        
        # Clean up trainer resources before starting next phase
        algo.stop()
        
    print("\n" + "=" * 60)
    print("GridPulse Curriculum Training Complete!")
    print(f"Final checkpoint saved to: {checkpoint_path}")
    print("=" * 60)
    
    return checkpoint_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a quick 1-minute smoke train")
    parser.add_argument("--india-mode", action="store_true", help="Enable India pricing restrictions (capped at 1.2x)")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
    args = parser.parse_args()
    
    train_curriculum(
        quick=args.quick,
        india_mode=args.india_mode,
        checkpoint_dir=args.checkpoint_dir
    )
