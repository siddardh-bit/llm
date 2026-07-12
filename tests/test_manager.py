import pytest
import numpy as np
from gridpulse.core.deterministic_manager import DeterministicManager

def test_single_line_allocation_hand_computed():
    manager = DeterministicManager()
    
    # Hand-computed case:
    # 2 active zones (say zone_1 and zone_2)
    # Zone 1: Demand = 10.0 MW, PTDF = 0.5
    # Zone 2: Demand = 20.0 MW, PTDF = 0.2
    # Other zones: Demand = 0.0 MW (or inactive)
    # Excess flow: 3.0 MW
    
    zone_demands = np.array([10.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    zone_ptdfs = np.zeros((37, 8))
    # Let line index 12 be congested
    congested_line_idx = 12
    zone_ptdfs[congested_line_idx] = [0.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    excess_flow = 3.0
    
    # Hand computations:
    # Denominator = 0.5 * 10.0 + 0.2 * 20.0 = 5.0 + 4.0 = 9.0
    # r_1 = 3.0 * (0.5 * 10.0) / 9.0 = 15.0 / 9.0 = 1.666667
    # r_2 = 3.0 * (0.2 * 20.0) / 9.0 = 12.0 / 9.0 = 1.333333
    # Both are within 35% clip bounds (3.5 MW and 7.0 MW respectively)
    
    allocations = manager.allocate_single_line(
        zone_demands,
        zone_ptdfs,
        congested_line_idx,
        excess_flow
    )
    
    assert len(allocations) == 8
    assert pytest.approx(allocations[0], abs=1e-5) == 1.666667
    assert pytest.approx(allocations[1], abs=1e-5) == 1.333333
    assert np.all(allocations[2:] == 0.0)

def test_multi_line_linprog():
    manager = DeterministicManager()
    zone_demands = np.array([10.0, 20.0, 15.0, 12.0, 8.0, 10.0, 15.0, 20.0])
    
    zone_ptdfs = np.zeros((37, 8))
    # Two lines congested: Line 1 and Line 2
    zone_ptdfs[1] = [0.4, 0.2, 0.1, 0.05, 0.0, 0.0, 0.0, 0.0]
    zone_ptdfs[2] = [0.1, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0]
    
    congested_lines = [
        {"line_id": 1, "loading": 110.0, "flow_mw": 5.0}, # excess = 5 * (1 - 95/110) = 0.6818 MW
        {"line_id": 2, "loading": 105.0, "flow_mw": 8.0}  # excess = 8 * (1 - 95/105) = 0.7619 MW
    ]
    
    allocations = manager.allocate_targets(zone_demands, zone_ptdfs, congested_lines)
    assert len(allocations) == 8
    # Assert reductions are capped at 35% of demands
    assert np.all(allocations <= 0.35 * zone_demands)
    assert np.all(allocations >= 0.0)
