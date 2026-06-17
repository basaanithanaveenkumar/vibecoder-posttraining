import pytest

from vibecoder.types import Domain, Trajectory
from vibecoder.sft.checkpoint import pass_at_k, dataset_pass_at_k
from vibecoder.sft import TwoStageSFT
from vibecoder.rl.long_context import LongContextRLConfig, enforce_no_truncation
from vibecoder.rl.curriculum import RLCurriculum, CurriculumStage
from vibecoder.rl.efficiency import efficiency_reward, EfficiencyConfig


def _traj(n_tokens, correct):
    return Trajectory(sample_id="s", prompt="p", completion="c",
                      num_tokens=n_tokens, reward=1.0 if correct else 0.0,
                      correct=correct)


def test_pass_at_k_estimator():
    assert pass_at_k(8, 0, 1) == 0.0
    assert pass_at_k(8, 8, 1) == 1.0
    # 4/8 correct, pass@1 == 0.5
    assert abs(pass_at_k(8, 4, 1) - 0.5) < 1e-9
    # pass@k is monotonic in k
    assert pass_at_k(8, 2, 4) > pass_at_k(8, 2, 1)


def test_dataset_pass_at_k():
    assert dataset_pass_at_k([(8, 8), (8, 0)], 1) == 0.5


def test_two_stage_selects_long_correct():
    sft = TwoStageSFT(base_model="base", min_long_tokens=100)
    data = [_traj(50, True), _traj(5000, True), _traj(9000, True), _traj(9000, False)]
    hard = sft.select_hard_long(data)
    assert all(t.correct for t in hard)
    assert all(t.num_tokens >= 100 for t in hard)
    assert _traj(50, True).num_tokens not in [t.num_tokens for t in hard]


def test_long_context_rejects_progressive_expansion():
    with pytest.raises(ValueError):
        LongContextRLConfig(progressive_expansion=True)


def test_long_context_drops_not_truncates():
    cfg = LongContextRLConfig(max_completion_tokens=1000)
    kept, dropped = enforce_no_truncation([_traj(500, True), _traj(5000, True)], cfg)
    assert len(kept) == 1
    assert dropped == 1


def test_curriculum_enforces_order():
    with pytest.raises(ValueError):
        RLCurriculum(stages=[
            CurriculumStage(Domain.CODE, 1),
            CurriculumStage(Domain.MATH, 1),
        ])
    # canonical order is fine
    RLCurriculum.canonical()


def test_efficiency_never_rewards_wrong_and_prefers_short():
    trajs = [_traj(100, True), _traj(500, True), _traj(300, False)]
    r = efficiency_reward(trajs, EfficiencyConfig(min_correct_for_pressure=2))
    assert r[2] == 0.0               # wrong answer scores 0
    assert r[0] > r[1]               # shorter correct answer scores higher
    assert r[0] >= 1.0               # correctness preserved as base
