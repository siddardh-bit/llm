import pytest
import numpy as np
from gridpulse.core.sim_engine import GridSim

def test_load_flow_and_ptdf():
    sim = GridSim()
    sim.reset_grid()
    
    # 1. Verify load flow converges on base grid
    success = sim.run_power_flow()
    assert success is True
    assert sim.last_load_flow_converged is True
    
    # 2. Check PTDF matrices shapes
    ptdf = sim.get_ptdf_matrix()
    assert ptdf.shape == (37, 33)
    assert isinstance(ptdf, np.ndarray)
    
    zone_ptdf = sim.get_zone_ptdf()
    assert zone_ptdf.shape == (37, 8)
    assert isinstance(zone_ptdf, np.ndarray)
    
def test_congestion_detection():
    sim = GridSim()
    sim.reset_grid()
    
    # Artificially lower line limits to force congestion on nominal load
    sim.net.line.max_i_ka /= 3.0
    
    success = sim.run_power_flow()
    assert success is True
    assert len(sim.congested_lines) > 0
    
    # Clean up
    sim.reset_grid()
