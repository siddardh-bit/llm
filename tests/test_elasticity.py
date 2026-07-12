import pytest
import numpy as np
from gridpulse.core.elasticity import ConsumerElasticityModel

def test_heterogeneous_elasticity_responses():
    model = ConsumerElasticityModel()
    model.reset()
    
    # 1. Base demands: 10 MW for all zones
    baseline = np.array([10.0] * 8)
    
    # Apply a high tariff of 2.0x to all zones
    multipliers = np.array([2.0] * 8)
    
    # To verify elasticity curves without noise confounding, we can temporarily set sigma = 0
    original_sigma = model.sigma
    model.sigma = 0.0
    
    eff_demands, curtailments = model.get_effective_demands(baseline, multipliers)
    
    # Restore sigma
    model.sigma = original_sigma
    
    # Zone 1 (Hospital, e = -0.05) should curtail very little
    # P_eff = 10 * 2^(-0.05) = 9.66 MW => Curtailment = 0.34 MW
    assert pytest.approx(eff_demands[0], abs=0.1) == 9.66
    assert pytest.approx(curtailments[0], abs=0.1) == 0.34
    
    # Zone 8 (EV Charging, e = -0.6) should curtail heavily
    # P_eff = 10 * 2^(-0.6) = 6.60 MW => Curtailment = 3.40 MW
    assert pytest.approx(eff_demands[7], abs=0.1) == 6.60
    assert pytest.approx(curtailments[7], abs=0.1) == 3.40
    
    # Verify relative response: Zone 8 curtailment must be greater than Zone 1
    assert curtailments[7] > curtailments[0]

def test_rebound_effect():
    model = ConsumerElasticityModel()
    model.reset()
    
    # Ensure no noise
    original_sigma = model.sigma
    model.sigma = 0.0
    
    baseline = np.array([10.0] * 8)
    
    # Step 1: Raise pricing to 2.0x to cause curtailment
    multipliers = np.array([2.0] * 8)
    eff_1, curtail_1 = model.get_effective_demands(baseline, multipliers)
    
    # Rebound beta = 0.45, k = 4
    # For Zone 8, curtailment_1 is ~3.40 MW
    # Scheduled rebound load = 0.45 * 3.40 = 1.53 MW total
    # Return per step = 1.53 / 4 = 0.3825 MW per step for next 4 steps
    expected_rebound_per_step = model.beta * curtail_1[7] / model.k_steps
    
    # Step 2: Return price to 1.0x (normal tariff)
    # The effective load should equal baseline (10.0 MW) + rebound (0.3825 MW) = 10.3825 MW
    multipliers_normal = np.array([1.0] * 8)
    eff_2, curtail_2 = model.get_effective_demands(baseline, multipliers_normal)
    
    assert pytest.approx(eff_2[7], abs=1e-3) == 10.0 + expected_rebound_per_step
    
    # Check that rebound persists for next 3 steps
    for step in range(3):
        eff, _ = model.get_effective_demands(baseline, multipliers_normal)
        assert pytest.approx(eff[7], abs=1e-3) == 10.0 + expected_rebound_per_step
        
    # On the 5th step, rebound buffer should be empty again, returning demand to exactly baseline (10.0)
    eff_final, _ = model.get_effective_demands(baseline, multipliers_normal)
    assert pytest.approx(eff_final[7], abs=1e-3) == 10.0
    
    # Restore sigma
    model.sigma = original_sigma
