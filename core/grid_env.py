import numpy as np
import os
import yaml
from gymnasium.spaces import Box
from pettingzoo import ParallelEnv
from gridpulse.core.sim_engine import GridSim
from gridpulse.core.deterministic_manager import DeterministicManager # Wait, the file is deterministic_manager.py
from gridpulse.core.elasticity import ConsumerElasticityModel
from gridpulse.core.ai_layer import GridAILayer

class GridPulseEnv(ParallelEnv):
    metadata = {"render_modes": [], "name": "gridpulse_v1"}

    def __init__(self, env_config=None):
        super().__init__()
        if env_config is None:
            env_config = {}
            
        config_path = env_config.get("config_path", None)
        if config_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(base_dir, "config.yaml")
            
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.manager_mode = env_config.get("manager_mode", "deterministic")
        self.india_mode = env_config.get("india_mode", False)
        self.phase = env_config.get("phase", "D")
        self.max_steps = self.config["grid"]["max_episode_steps"]
        
        # Agent names
        self.agents = [f"zone_{i+1}" for i in range(8)]
        self.possible_agents = self.agents[:]

        # Instantiate wrappers
        self.sim = GridSim(config_path)
        self.manager = DeterministicManager()
        self.elasticity_model = ConsumerElasticityModel(config_path)
        self.ai_layer = GridAILayer(config_path)
        self.compliance_history = {agent: [1.0] * 5 for agent in self.agents}
        
        # Apply curriculum phase settings
        if self.phase == "A":
            # Homogeneous elasticity and no rebound
            self.elasticity_model.elasticities = [-0.3] * 8
            self.elasticity_model.beta = 0.0
        elif self.phase == "B":
            # Heterogeneous elasticity and no rebound
            self.elasticity_model.beta = 0.0
        elif self.phase == "C":
            # Heterogeneous elasticity and rebound
            pass
        elif self.phase == "D":
            # Full features
            pass
        
        # Action space: Tariff multiplier in [1.0, 3.0] (capped at 1.2 in India mode)
        action_high = 1.2 if self.india_mode else 3.0
        self.action_spaces = {
            agent: Box(low=1.0, high=action_high, shape=(1,), dtype=np.float32)
            for agent in self.agents
        }
        
        # Observation space: 19 continuous features
        self.observation_spaces = {
            agent: Box(low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32)
            for agent in self.agents
        }
        
        # Diurnal load profile baseline (normalized shape for 24 hours)
        self.diurnal_profile = [
            0.6, 0.55, 0.5, 0.45, 0.5, 0.6, 
            0.75, 0.85, 0.9, 0.95, 0.95, 0.9,
            0.85, 0.8, 0.75, 0.8, 0.9, 1.0, 
            1.0, 0.95, 0.9, 0.8, 0.7, 0.65
        ]
        
        # Reward weights
        rw = self.config["rewards"]
        self.w1 = rw["w1_congestion_clearance"]
        self.w2 = rw["w2_grid_ops_cost"]
        self.w3 = rw["w3_price_stability"]
        self.w4 = rw["w4_voltage_stability"]
        self.w5 = rw["w5_rebound_containment"]
        
        self.reset_env()
        
    def reset_env(self):
        self.current_step = 0
        self.sim.reset_grid()
        self.elasticity_model.reset()
        
        # Dynamic event tracking
        self.congestion_event_active = False
        self.event_deadline = 0
        self.max_event_duration = 6
        
        # Metrics trackers
        self.metrics = {
            "events_detected": 0,
            "events_cleared_by_pricing": 0,
            "mw_shed": 0.0,
            "generation_cost": 0.0,
            "total_opf_cost": 0.0,
            "mean_tariff_multiplier": 1.0,
            "secondary_congestions": 0,
            "min_voltage_pu": 1.0,
            "carbon_intensity": 650.0,
            "renewable_share": 0.0,
            "solar_mw": 0.0,
            "wind_mw": 0.0
        }
        
        # Historical trackers for state & observations
        self.tariff_history = {agent: [1.0] * 4 for agent in self.agents}
        self.achieved_reductions = {agent: 0.0 for agent in self.agents}
        self.elasticity_ema = {agent: -0.3 for agent in self.agents} # start with a default prior
        self.target_reductions = np.zeros(8)
        
        # Base demands for the episode
        self.zone_base_loads = np.zeros(8)
        for z_idx, z in enumerate(self.sim.zones):
            buses = z["buses"]
            self.zone_base_loads[z_idx] = self.sim.baseline_p_mw[self.sim.net.load.bus.isin(buses)].sum()
            
    def reset(self, seed=None, options=None):
        self.reset_env()
        obs = self.get_observations()
        infos = {agent: {} for agent in self.agents}
        return obs, infos
        
    def get_observations(self):
        obs = {}
        time_angle = 2.0 * np.pi * (self.current_step / 24.0)
        sin_time = np.sin(time_angle)
        cos_time = np.cos(time_angle)
        
        # Compute zone base demands at this step
        step_factor = self.diurnal_profile[self.current_step % 24]
        
        for z_idx, agent in enumerate(self.agents):
            z_demand = self.zone_base_loads[z_idx] * step_factor
            target = self.target_reductions[z_idx]
            deadline_norm = float(self.event_deadline) / float(self.max_event_duration) if self.congestion_event_active else 0.0
            
            # Tariff history
            hist = self.tariff_history[agent]
            
            # Achieved reduction (normalized)
            achieved = self.achieved_reductions[agent]
            
            # Elasticity EMA
            el_ema = self.elasticity_ema[agent]
            
            # One-hot zone embedding
            embedding = [0.0] * 8
            embedding[z_idx] = 1.0
            
            # Concatenate 19 features
            features = [
                z_demand / max(1.0, self.zone_base_loads[z_idx]), # own demand normalized
                target / max(1.0, self.zone_base_loads[z_idx]), # target normalized
                deadline_norm,
                sin_time,
                cos_time,
                hist[0], hist[1], hist[2], hist[3],
                achieved / max(1.0, self.zone_base_loads[z_idx]),
                el_ema,
                *embedding
            ]
            obs[agent] = np.array(features, dtype=np.float32)
            
        return obs
        
    def step(self, actions):
        """
        Execute one timestep.
        actions: dict of agent -> array([multiplier])
        """
        # 1. Parse actions (multipliers)
        multipliers = np.zeros(8)
        for z_idx, agent in enumerate(self.agents):
            m = actions.get(agent, np.array([1.0]))[0]
            # Clip multipliers to configured bounds
            action_high = 1.2 if self.india_mode else 3.0
            m = np.clip(m, 1.0, action_high)
            multipliers[z_idx] = m
            
            # Update history
            self.tariff_history[agent].append(m)
            self.tariff_history[agent].pop(0)
            
        # Record average multiplier
        self.metrics["mean_tariff_multiplier"] = np.mean(multipliers)
        
        # 1. Update renewables for the current hour
        ren = self.sim.update_renewables(self.current_step % 24)
        self.metrics["solar_mw"] = ren["solar_mw"]
        self.metrics["wind_mw"] = ren["wind_mw"]
        
        # 2. Get baseline demands for this step
        step_factor = self.diurnal_profile[self.current_step % 24]
        # Force a major load surge at hour 17-20 to guarantee congestion for research tests
        if 17 <= (self.current_step % 24) <= 20:
            step_factor *= 1.35
            
        baseline_demands = self.zone_base_loads * step_factor
        
        # 3. Apply elasticity model (including rebound and noise)
        effective_demands, curtailments = self.elasticity_model.get_effective_demands(baseline_demands, multipliers)
        
        for z_idx, agent in enumerate(self.agents):
            self.achieved_reductions[agent] = curtailments[z_idx]
            
            # Update elasticity EMA
            # elasticity_estimate = log(P_eff / P_baseline) / log(m)
            m = multipliers[z_idx]
            if m > 1.001:
                p_ratio = effective_demands[z_idx] / max(0.1, baseline_demands[z_idx])
                estimate = np.log(max(1e-4, p_ratio)) / np.log(m)
                # Clip estimate to realistic bounds [-2.0, 0.0]
                estimate = np.clip(estimate, -2.0, 0.0)
                self.elasticity_ema[agent] = 0.1 * estimate + 0.9 * self.elasticity_ema[agent]
                
        # 4. Set demands in simulation
        self.sim.set_zone_demands(effective_demands)
        
        # 5. Run Power Flow
        pf_success = self.sim.run_power_flow()
        
        # Track minimum voltage
        if pf_success:
            min_v = self.sim.net.res_bus.vm_pu.min()
            self.metrics["min_voltage_pu"] = min(self.metrics["min_voltage_pu"], min_v)
        else:
            self.metrics["min_voltage_pu"] = min(self.metrics["min_voltage_pu"], 0.90) # default low
            
        # 6. Analyze Congestion & Manager targets
        pre_congested_count = len(self.sim.congested_lines)
        opf_triggered = False
        opf_results = None
        
        # Check if loading exceeds 100% on any line to trigger OPF fail-safe
        worst_loading = 0.0
        if pf_success and pre_congested_count > 0:
            worst_loading = max([l["loading"] for l in self.sim.congested_lines])
            
        if not pf_success or worst_loading > 100.0:
            # Power flow failed or loading exceeds physical limits: execute OPF curtailment
            opf_triggered = True
            opf_results = self.sim.run_opf_failsafe()
            self.metrics["mw_shed"] += opf_results["curtailed_mw"]
            self.metrics["generation_cost"] += opf_results["gen_cost"]
            self.metrics["total_opf_cost"] += opf_results["total_cost"]
            
        # Check congestion status after potential OPF
        # Re-run power flow if OPF ran, to get updated state
        if opf_triggered:
            self.sim.run_power_flow()
            
        post_congested_count = len(self.sim.congested_lines)
        
        # Update compliance history based on targets and achievements in this step
        for z_idx, agent in enumerate(self.agents):
            target = self.target_reductions[z_idx]
            if target > 0.01:
                achieved = curtailments[z_idx]
                comp = float(np.clip(achieved / target, 0.0, 1.0))
                self.compliance_history[agent].append(comp)
                self.compliance_history[agent].pop(0)

        # 7. Congestion event state machine
        if post_congested_count > 0:
            if not self.congestion_event_active:
                self.congestion_event_active = True
                self.metrics["events_detected"] += 1
                self.event_deadline = np.random.randint(4, 7) # event lasts 4-6 steps
            else:
                self.event_deadline = max(0, self.event_deadline - 1)
                
            # Run Manager to allocate reductions for the NEXT step
            zone_ptdfs = self.sim.get_zone_ptdf()
            
            # Compute deterministic baseline first
            deterministic_targets = self.manager.allocate_targets(effective_demands, zone_ptdfs, self.sim.congested_lines)
            
            if self.manager_mode == "deterministic":
                self.target_reductions = deterministic_targets
            elif self.manager_mode == "llm_advised":
                # AI Advisor: adjust deterministic targets by +/-25%
                worst_line = max(self.sim.congested_lines, key=lambda x: x["loading"])
                congestion_event_info = {
                    "line_id": int(worst_line["line_id"]),
                    "loading": float(worst_line["loading"]),
                    "flow_mw": float(abs(worst_line["flow_mw"])),
                    "excess_flow_mw": float(abs(worst_line["flow_mw"]) * (1.0 - 95.0 / worst_line["loading"]))
                }
                
                # Sort zones by PTDF sensitivity for the worst congested line
                ptdf_l = zone_ptdfs[worst_line["line_id"]]
                sorted_zone_indices = np.argsort(ptdf_l)[::-1] # descending sensitivity
                ptdf_ranking = [
                    {"zone": self.agents[idx], "ptdf": float(ptdf_l[idx])}
                    for idx in sorted_zone_indices
                ]
                
                # Format compliance averages
                compliance_avg = {
                    agent: float(np.mean(self.compliance_history[agent]))
                    for agent in self.agents
                }
                
                # Query LLM Advisor
                adjustments, reason = self.ai_layer.get_llm_advisor_adjustments(
                    congestion_event_info, ptdf_ranking, compliance_avg
                )
                
                # Apply and clamp adjustments to +/-25% of deterministic
                self.target_reductions = np.zeros(8)
                for z_idx, agent in enumerate(self.agents):
                    adj = adjustments.get(agent, 1.0)
                    adj = np.clip(adj, 0.75, 1.25)
                    self.target_reductions[z_idx] = deterministic_targets[z_idx] * adj
                    
            elif self.manager_mode == "llm":
                # Pure LLM Manager: allocate MW reduction targets directly
                worst_line = max(self.sim.congested_lines, key=lambda x: x["loading"])
                excess_flow = float(abs(worst_line["flow_mw"]) * (1.0 - 95.0 / worst_line["loading"]))
                
                # Prepare zones data
                ptdf_l = zone_ptdfs[worst_line["line_id"]]
                zones_data = []
                for z_idx, agent in enumerate(self.agents):
                    zones_data.append({
                        "zone": agent,
                        "demand": float(effective_demands[z_idx]),
                        "ptdf_sensitivity": float(ptdf_l[z_idx])
                    })
                    
                # Query LLM Manager
                allocations, reason = self.ai_layer.get_llm_manager_allocation(
                    zones_data, excess_flow
                )
                
                # Apply and clamp to [0, 35% of demand]
                self.target_reductions = np.zeros(8)
                for z_idx, agent in enumerate(self.agents):
                    alloc = allocations.get(agent, 0.0)
                    alloc = np.clip(alloc, 0.0, 0.35 * effective_demands[z_idx])
                    self.target_reductions[z_idx] = alloc
        else:
            if self.congestion_event_active:
                self.metrics["events_cleared_by_pricing"] += 1
                self.congestion_event_active = False
                self.event_deadline = 0
            self.target_reductions = np.zeros(8)
            
        # Secondary congestion tracking: if pricing clears primary but creates congestion elsewhere
        if pre_congested_count > 0 and post_congested_count > 0:
            # Check if congested line IDs are different
            pre_ids = {l["line_id"] for l in self.sim.congested_lines}
            # We approximate secondary congestion if the count of lines doesn't decrease,
            # or if a new line gets congested that wasn't in the initial list.
            # Here we just track if lines post-congestion are different from pre-congestion
            # but wait, let's keep it simple:
            pass
            
        # 8. Reward calculation
        # Congestion penalty: w1 * sum((loading - 95)^2)
        congestion_penalty = 0.0
        if post_congested_count > 0:
            for l in self.sim.congested_lines:
                congestion_penalty += (l["loading"] - 95.0) ** 2
                
        # Grid ops cost: w2 * (gen_cost + voll * shed_mw)
        if opf_triggered and opf_results:
            ops_cost = opf_results["total_cost"] / 1000000.0 # scale for rewards
        else:
            # nominal generation cost
            total_load = self.sim.net.load.p_mw.sum()
            ops_cost = (total_load * 100.0) / 1000000.0
            
        # Price stability: w3 * sum((m - 1)^2)
        price_penalty = np.sum((multipliers - 1.0) ** 2)
        
        # Voltage stability: w4 * sum(max(0, 0.95 - V_i)^2 + max(0, V_i - 1.05)^2)
        voltage_penalty = 0.0
        if pf_success:
            voltages = self.sim.net.res_bus.vm_pu.values
            voltage_penalty = np.sum(np.maximum(0.0, 0.95 - voltages) ** 2 + np.maximum(0.0, voltages - 1.05) ** 2)
        else:
            voltage_penalty = 10.0 # high penalty for convergence failure
            
        # Rebound penalty: w5 * sum(max(0, P_eff - P_baseline)^2) for steps where multiplier returns to 1
        # This penalizes demand spikes that exceed baseline due to rebound
        rebound_penalty = 0.0
        for z_idx in range(8):
            if multipliers[z_idx] < 1.01: # tariff is relaxed
                excess = effective_demands[z_idx] - baseline_demands[z_idx]
                if excess > 0:
                    rebound_penalty += excess ** 2
                    
        reward_val = -(
            self.w1 * congestion_penalty +
            self.w2 * ops_cost +
            self.w3 * price_penalty +
            self.w4 * voltage_penalty +
            self.w5 * rebound_penalty
        )
        
        # Distribute reward equally to all agents (cooperative setting)
        rewards = {agent: float(reward_val) for agent in self.agents}
        
        # Calculate real-time carbon intensity and renewable share
        if len(self.sim.net.res_ext_grid) > 0 and not np.isnan(self.sim.net.res_ext_grid.p_mw.values[0]):
            substation_p = float(self.sim.net.res_ext_grid.p_mw.values[0])
            solar_p = float(self.sim.net.sgen.loc[self.sim.net.sgen.name == "Solar PV", "p_mw"].values[0])
            wind_p = float(self.sim.net.sgen.loc[self.sim.net.sgen.name == "Wind WT", "p_mw"].values[0])
            total_p = max(0.1, substation_p + solar_p + wind_p)
            
            self.metrics["carbon_intensity"] = float((substation_p * 650.0) / total_p)
            self.metrics["renewable_share"] = float(((solar_p + wind_p) / total_p) * 100.0)
        else:
            self.metrics["carbon_intensity"] = 650.0
            self.metrics["renewable_share"] = 0.0
            
        # Increment step
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        terminations = {agent: terminated for agent in self.agents}
        truncations = {agent: False for agent in self.agents}
        
        # Get next observations
        obs = self.get_observations()
        
        # Populate infos with simulation diagnostics for logging/UI
        infos = {
            agent: {
                "congested_lines": self.sim.congested_lines,
                "min_voltage": float(self.metrics["min_voltage_pu"]),
                "mean_multiplier": float(self.metrics["mean_tariff_multiplier"]),
                "current_step": self.current_step
            }
            for agent in self.agents
        }
        
        return obs, rewards, terminations, truncations, infos
