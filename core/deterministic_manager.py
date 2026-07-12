import numpy as np
import scipy.optimize as opt

class DeterministicManager:
    def __init__(self):
        pass

    def allocate_single_line(self, zone_demands, zone_ptdfs, line_idx, excess_flow_mw):
        """
        Allocate target reductions to 8 zones for a single congested line.
        Formula: r_n = excess_flow * (PTDF[l][n] * P_n) / sum(PTDF[l][k] * P_k)
        Clipped at 35% of zone demand.
        """
        n_zones = len(zone_demands)
        ptdf_l = zone_ptdfs[line_idx]  # shape (n_zones,)
        
        # Only allocate to zones with positive PTDF (reducing load reduces flow)
        positive_ptdf = np.maximum(ptdf_l, 0.0)
        
        weighted_terms = positive_ptdf * zone_demands
        total_weight = np.sum(weighted_terms)
        
        if total_weight <= 0:
            # Fallback if no zone has positive PTDF
            return np.zeros(n_zones)
            
        r = excess_flow_mw * (weighted_terms / total_weight)
        
        # Clip at 35% of zone demand
        r_clipped = np.minimum(r, 0.35 * zone_demands)
        return r_clipped

    def allocate_targets(self, zone_demands, zone_ptdfs, congested_lines):
        """
        Determine target reductions for 8 zones.
        If 1 line congested: use single-line formula.
        If >1 line congested: use scipy.optimize.linprog.
        """
        n_zones = len(zone_demands)
        if len(congested_lines) == 0:
            return np.zeros(n_zones)
            
        if len(congested_lines) == 1:
            line = congested_lines[0]
            line_id = line["line_id"]
            loading = line["loading"]
            flow_mw = abs(line["flow_mw"])
            # Excess flow estimate: flow_mw * (1.0 - 95.0 / loading)
            excess_flow = flow_mw * (1.0 - 95.0 / loading)
            return self.allocate_single_line(zone_demands, zone_ptdfs, line_id, excess_flow)
            
        # Multi-line congestion LP formulation
        # Minimize sum(r_n)
        c = np.ones(n_zones)
        
        A_ub = []
        b_ub = []
        
        for line in congested_lines:
            line_id = line["line_id"]
            loading = line["loading"]
            flow_mw = abs(line["flow_mw"])
            excess_flow = flow_mw * (1.0 - 95.0 / loading)
            
            # Constraint: sum(PTDF[l][n] * r_n) >= excess_flow
            # In linprog: A_ub * r <= b_ub  =>  -PTDF * r <= -excess_flow
            ptdf_l = zone_ptdfs[line_id]
            
            A_ub.append(-ptdf_l)
            b_ub.append(-excess_flow)
            
        A_ub = np.array(A_ub)
        b_ub = np.array(b_ub)
        
        # Bounds: 0 <= r_n <= 0.35 * P_n
        bounds = [(0.0, 0.35 * d) for d in zone_demands]
        
        try:
            res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
            if res.success:
                return res.x
        except Exception:
            pass
            
        # Fallback to single-line allocation for the worst congested line
        worst_line = max(congested_lines, key=lambda x: x["loading"])
        line_id = worst_line["line_id"]
        loading = worst_line["loading"]
        flow_mw = abs(worst_line["flow_mw"])
        excess_flow = flow_mw * (1.0 - 95.0 / loading)
        return self.allocate_single_line(zone_demands, zone_ptdfs, line_id, excess_flow)
