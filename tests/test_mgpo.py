import math

import numpy as np

from vibecoder.rl.mgpo import (
    MGPO, MGPOConfig, bernoulli_entropy, group_advantages, maxent_weight,
)


def test_maxent_weight_peaks_at_half():
    assert maxent_weight(0.5) == 1.0
    assert maxent_weight(0.0) == 0.0
    assert maxent_weight(1.0) == 0.0
    # monotonic increase from 0 -> 0.5
    assert maxent_weight(0.1) < maxent_weight(0.3) < maxent_weight(0.5)
    # symmetric around 0.5
    assert math.isclose(maxent_weight(0.2), maxent_weight(0.8), rel_tol=1e-9)


def test_bernoulli_entropy_bounds():
    assert bernoulli_entropy(0.0) == 0.0
    assert bernoulli_entropy(1.0) == 0.0
    assert math.isclose(bernoulli_entropy(0.5), math.log(2), rel_tol=1e-9)


def test_group_advantages_zero_for_constant_rewards():
    adv = group_advantages([1.0, 1.0, 1.0, 1.0])
    assert np.allclose(adv, 0.0)


def test_group_advantages_standardized():
    adv = group_advantages([0.0, 1.0])
    assert math.isclose(adv.mean(), 0.0, abs_tol=1e-9)


def test_saturated_groups_get_low_weight():
    mgpo = MGPO(MGPOConfig())
    easy = mgpo.group_loss(rewards=[1, 1, 1, 1], logprobs=[-1, -1, -1, -1])
    mixed = mgpo.group_loss(rewards=[1, 0, 1, 0], logprobs=[-1, -1, -1, -1])
    assert easy.weight == 0.0          # nothing to learn
    assert mixed.weight > easy.weight  # mixed group is informative


def test_batch_update_runs():
    mgpo = MGPO(MGPOConfig())
    out = mgpo.batch_update([
        {"rewards": [1, 0, 1, 0], "logprobs": [-1.0, -1.2, -0.9, -1.1]},
        {"rewards": [1, 1, 1, 0], "logprobs": [-0.8, -0.7, -0.9, -1.5]},
    ])
    assert out["n_groups"] == 2
    assert 0.0 <= out["mean_pass_rate"] <= 1.0
