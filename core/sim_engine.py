import pandapower as pp
import pandapower.networks as pn
import numpy as np
import yaml
import os
from pandapower.pypower.makePTDF import makePTDF

class GridSim:
    def __init__(self, config_path=None):
        if config_path is None:
            # Locate config relative to this file
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(base_dir, "config.yaml")
        
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.net_name = self.config["grid"]["network_name"]
        self.voll = self.config["grid"]["voll_rs_per_mwh"]
        self.congestion_threshold = self.config["grid"]["congestion_threshold_percent"]
        self.voltage_min = self.config["grid"]["voltage_lower_bound_pu"]
        self.voltage_max = self.config["grid"]["voltage_upper_bound_pu"]
        
        # Load network
        if self.net_name == "case33bw":
            self.net = pn.case33bw()
            # Create renewable static generators at bus 14 (Z5) and bus 24 (Z4)
            pp.create_sgen(self.net, bus=14, p_mw=0.0, q_mvar=0.0, name="Solar PV")
            pp.create_sgen(self.net, bus=24, p_mw=0.0, q_mvar=0.0, name="Wind WT")
        else:
            raise ValueError(f"Unknown network name: {self.net_name}")
            
        # Calibrate line capacities max_i_ka to provide 1.35x headroom on nominal load
        pp.runpp(self.net, numba=False)
        self.net.line["max_i_ka"] = self.net.res_line.i_ka * 1.35
            
        # Extract zone mappings
        self.zones = self.config["zones"]
        self.bus_to_zone = {}
        for zone_idx, z in enumerate(self.zones):
            for b in z["buses"]:
                self.bus_to_zone[b] = zone_idx
                 
        # Cache baseline load values (loads are usually attached to buses)
        # Note: pp.networks.case33bw has loads on buses 1 to 32
        self.baseline_p_mw = self.net.load.p_mw.copy()
        self.baseline_q_mvar = self.net.load.q_mvar.copy()
        
        # Initialize results variables
        self.last_load_flow_converged = True
        self.congested_lines = []
        
    def reset_grid(self):
        """Reset grid to baseline loads."""
        self.net.load.p_mw = self.baseline_p_mw.copy()
        self.net.load.q_mvar = self.baseline_q_mvar.copy()
        self.net.load.controllable = False
        # Reset sgen outputs
        if "sgen" in self.net and len(self.net.sgen) > 0:
            self.net.sgen.p_mw = 0.0
            self.net.sgen.q_mvar = 0.0
        self.congested_lines = []
        self.last_load_flow_converged = True

    def update_renewables(self, hour):
        """Update solar and wind generation based on the hour of the day."""
        # Solar PV max = 1.0 MW, Wind max = 0.7 MW
        # Solar peaks at 12:00 (hour 12)
        solar_rad = max(0.0, np.sin(np.pi * max(0.0, hour - 6) / 12)) if 6 <= hour <= 18 else 0.0
        solar_p = 1.0 * solar_rad
        
        # Wind peaks at night/morning (cosine profile) with 10% random noise
        wind_p = 0.7 * (0.5 + 0.3 * np.cos(2 * np.pi * hour / 24) + 0.1 * np.random.randn())
        wind_p = max(0.0, min(wind_p, 1.2)) # clip bounds
        
        # Set values in pandapower
        if "sgen" in self.net and len(self.net.sgen) > 0:
            self.net.sgen.loc[self.net.sgen.name == "Solar PV", "p_mw"] = solar_p
            self.net.sgen.loc[self.net.sgen.name == "Wind WT", "p_mw"] = wind_p
            
        return {
            "solar_mw": float(solar_p),
            "wind_mw": float(wind_p)
        }
        
    def set_zone_demands(self, zone_demands):
        """
        Set demands for each zone.
        zone_demands: list/dict of active power demand (MW) for each of the 8 zones.
        We will scale the baseline loads of buses in each zone to match the requested demand.
        """
        for zone_idx, z in enumerate(self.zones):
            buses = z["buses"]
            target_p = zone_demands[zone_idx]
            
            # Find loads attached to these buses
            load_mask = self.net.load.bus.isin(buses)
            if not load_mask.any():
                continue
                
            total_baseline_p = self.baseline_p_mw[load_mask].sum()
            if total_baseline_p > 0:
                scale = target_p / total_baseline_p
                self.net.load.loc[load_mask, "p_mw"] = self.baseline_p_mw[load_mask] * scale
                # Maintain constant power factor for reactive power
                self.net.load.loc[load_mask, "q_mvar"] = self.baseline_q_mvar[load_mask] * scale
            else:
                # Fallback if baseline is 0
                num_loads = load_mask.sum()
                self.net.load.loc[load_mask, "p_mw"] = target_p / num_loads
                self.net.load.loc[load_mask, "q_mvar"] = (target_p * 0.1) / num_loads

    def run_power_flow(self):
        """Run AC power flow and return convergence status."""
        try:
            pp.runpp(self.net, numba=False)
            self.last_load_flow_converged = True
        except Exception:
            self.last_load_flow_converged = False
            return False
            
        # Detect congested lines (>95% loading)
        loadings = self.net.res_line.loading_percent.values
        self.congested_lines = []
        for line_idx, loading in enumerate(loadings):
            if loading > self.congestion_threshold:
                self.congested_lines.append({
                    "line_id": line_idx,
                    "loading": loading,
                    "flow_mw": self.net.res_line.p_from_mw.values[line_idx],
                    "max_i_ka": self.net.line.max_i_ka.values[line_idx]
                })
        return True

    def get_ptdf_matrix(self):
        """
        Compute the PTDF matrix using PYPOWER's makePTDF.
        Returns a numpy array of shape (n_lines, n_buses).
        """
        if not self.last_load_flow_converged:
            # Run a quick backup run to make sure _ppc is populated
            pp.runpp(self.net, numba=False)
            
        ppc = self.net._ppc
        baseMVA = ppc["baseMVA"]
        bus = ppc["bus"]
        branch = ppc["branch"]
        
        # Compute PTDF with slack bus 0 (reference bus)
        ptdf = makePTDF(baseMVA, bus, branch)
        return ptdf

    def get_zone_ptdf(self):
        """
        Aggregate PTDF matrix to zone level.
        Returns a matrix of shape (n_lines, n_zones).
        For zone z, the sensitivity is the average of its bus sensitivities.
        """
        ptdf = self.get_ptdf_matrix()
        n_lines = ptdf.shape[0]
        n_zones = len(self.zones)
        zone_ptdf = np.zeros((n_lines, n_zones))
        
        for zone_idx, z in enumerate(self.zones):
            buses = z["buses"]
            # Convert bus index to pypower bus internal index
            # pandapower maps net.bus index directly to ppc bus index in case33bw
            zone_ptdf[:, zone_idx] = np.mean(ptdf[:, buses], axis=1)
            
        return zone_ptdf

    def run_opf_failsafe(self):
        """
        Execute OPF fail-safe to curtail load at VoLL when pricing fails.
        Returns a dict containing generation cost, curtailed MW, and curtailment cost.
        """
        # Configure loads to be controllable
        self.net.load["controllable"] = True
        self.net.load["min_p_mw"] = 0.0
        # self.net.load.p_mw represents the current load target (after consumer response)
        self.net.load["max_p_mw"] = self.net.load["p_mw"]
        self.net.load["min_q_mvar"] = 0.0
        self.net.load["max_q_mvar"] = self.net.load["q_mvar"]
        
        # Clear existing poly costs
        if "poly_cost" in self.net:
            # Remove all rows
            self.net.poly_cost = self.net.poly_cost.drop(self.net.poly_cost.index)
            
        # Add generator costs (external grid)
        # External grid is represented as a generator/ext_grid
        pp.create_poly_cost(self.net, 0, "ext_grid", cp1_eur_per_mw=100.0) # nominal gen cost in Rs/MW
        
        # Add curtailment cost at VoLL
        # VoLL is ₹8,00,000 / MWh
        # Minimizing total cost: GenCost + VoLL * Curtailment
        # Minimizing -VoLL * Load_p is equivalent to minimizing VoLL * Curtailment
        for load_idx in self.net.load.index:
            pp.create_poly_cost(self.net, load_idx, "load", cp1_eur_per_mw=-self.voll)
            
        try:
            pp.runopp(self.net, numba=False)
            success = True
        except Exception:
            success = False
            
        if success:
            curtailed_mw = 0.0
            actual_load_mw = 0.0
            nominal_load_mw = 0.0
            
            for load_idx in self.net.load.index:
                nom = self.net.load.loc[load_idx, "max_p_mw"]
                act = self.net.res_load.loc[load_idx, "p_mw"]
                curtailed_mw += max(0.0, nom - act)
                actual_load_mw += act
                nominal_load_mw += nom
                
            gen_cost = self.net.res_ext_grid.p_mw.values[0] * 100.0 # Rs
            curtailment_cost = curtailed_mw * self.voll
            
            # Restore controllability flag
            self.net.load["controllable"] = False
            return {
                "success": True,
                "curtailed_mw": curtailed_mw,
                "curtailment_cost": curtailment_cost,
                "gen_cost": gen_cost,
                "total_cost": gen_cost + curtailment_cost
            }
        else:
            # Fallback if OPF fails to converge - hard curtailment
            self.net.load["controllable"] = False
            # Return high loss values
            total_p = self.net.load.p_mw.sum()
            return {
                "success": False,
                "curtailed_mw": total_p * 0.5, # assume 50% shed
                "curtailment_cost": (total_p * 0.5) * self.voll,
                "gen_cost": total_p * 0.5 * 100.0,
                "total_cost": (total_p * 0.5) * self.voll + (total_p * 0.5 * 100.0)
            }
