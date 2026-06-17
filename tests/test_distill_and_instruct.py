from vibecoder.types import Domain, Trajectory
from vibecoder.distill import SelfDistiller, DistillConfig, collect_verified
from vibecoder.instruct import (
    InstructRL, RuleValidator, RubricRewardModel, is_valid_json, max_words,
)
from vibecoder.instruct.instruct_rl import combine_rewards, InstructRLConfig


def _traj(sid, comp, reward, n=100):
    return Trajectory(sample_id=sid, prompt="p", completion=comp,
                      num_tokens=n, reward=reward, correct=reward >= 1.0)


def test_collect_verified_keeps_only_full_reward():
    trajs = [_traj("a", "x", 1.0), _traj("b", "y", 0.5), _traj("c", "z", 0.0)]
    assert len(collect_verified(trajs)) == 1


def test_self_distill_dedups_and_balances():
    rollouts = {
        Domain.MATH: [_traj("m1", "sol", 1.0), _traj("m1", "sol", 1.0)],  # dup
        Domain.CODE: [_traj("c1", "code", 1.0)],
    }
    d = SelfDistiller(student_init="base", config=DistillConfig(per_domain_cap=10))
    out = d.distill(rollouts)
    assert out["n_examples"] == 2     # one math (deduped) + one code


def test_rule_validator_scoring():
    v = RuleValidator().add("json", is_valid_json).add("short", max_words(5))
    assert v.score('{"a": 1}') == 1.0
    assert v.score("this is not json and it is too long") < 1.0
    assert "json" in v.failures("plain text")


def test_rubric_gated_on_rules():
    v = RuleValidator().add("json", is_valid_json)
    rm = RubricRewardModel(rubric=["helpful"])
    cfg = InstructRLConfig(gate_rubric_on_rules=True)
    # rule fails -> rubric zeroed out
    rb = combine_rewards("text response with no json", v, rm, "give json", cfg=cfg)
    assert rb.rubric == 0.0


def test_instruct_reward_prefers_compliant():
    v = RuleValidator().add("json", is_valid_json).add("short", max_words(40))
    rm = RubricRewardModel(rubric=["helpful"])
    inst = InstructRL(v, rm)
    good = inst.reward("give json", '{"answer": 42}')
    bad = inst.reward("give json", "rambling " * 60)
    assert good > bad
