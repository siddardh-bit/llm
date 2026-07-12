import numpy as np
import yaml
import os

class ConsumerElasticityModel:
    def __init__(self, config_path=None):
        if config_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(base_dir, "config.yaml")
            
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
            
        self.sigma = config["elasticity_model"]["noise_sigma"]
        self.beta = config["elasticity_model"]["rebound_beta"]
        self.k_steps = config["elasticity_model"]["rebound_steps"]
        
        # Load elasticities
        self.elasticities = [z["elasticity"] for z in config["zones"]]
        self.n_zones = len(self.elasticities)
        
        # Rebound buffers: dict of zone_idx -> list of length k_steps + 1
        # Stores scheduled rebounds for future steps
        self.rebound_buffers = {z_idx: [0.0] * (self.k_steps + 1) for z_idx in range(self.n_zones)}
        
    def reset(self):
        """Reset rebound buffers."""
        self.rebound_buffers = {z_idx: [0.0] * (self.k_steps + 1) for z_idx in range(self.n_zones)}
        
    def get_effective_demands(self, baseline_demands, multipliers):
        """
        Calculate effective demand for each zone given the tariff multiplier.
        P_eff = P_baseline * m^e * eta + P_rebound
        Where:
          - eta = exp(N(0, sigma^2))
          - P_rebound is fetched from buffer and then advanced.
        """
        effective_demands = np.zeros(self.n_zones)
        curtailments = np.zeros(self.n_zones)
        
        for z_idx in range(self.n_zones):
            p_base = baseline_demands[z_idx]
            m = multipliers[z_idx]
            e = self.elasticities[z_idx]
            
            # 1. Noise term
            epsilon = np.random.normal(0.0, self.sigma)
            eta = np.exp(epsilon)
            
            # 2. Priced demand
            p_priced = p_base * (m ** e) * eta
            
            # 3. Retrieve scheduled rebound load for this step
            p_rebound = self.rebound_buffers[z_idx][0]
            
            # 4. Total demand
            p_eff = p_priced + p_rebound
            effective_demands[z_idx] = p_eff
            
            # 5. Calculate curtailment (reduction relative to baseline)
            # Curtailment is the reduction caused by pricing (p_base - p_priced)
            curtailment = max(0.0, p_base - p_priced)
            curtailments[z_idx] = curtailment
            
            # 6. Schedule future rebound: beta * curtailment distributed over next k steps
            rebound_total = self.beta * curtailment
            rebound_per_step = rebound_total / self.k_steps
            
            # Add to future steps (indices 1 to k_steps in the buffer)
            for step in range(1, self.k_steps + 1):
                self.rebound_buffers[z_idx][step] += rebound_per_step
                
            # 7. Advance rebound buffer: pop first element (which we just used) and append a 0.0
            self.rebound_buffers[z_idx].pop(0)
            self.rebound_buffers[z_idx].append(0.0)
            
        return effective_demands, curtailments
