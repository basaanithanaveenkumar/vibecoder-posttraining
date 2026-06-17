from vibecoder.data import SyntheticGenerator, FilterPipeline, dedup
from vibecoder.data.filtering import credible_only, majority_vote_consistency, min_length
from vibecoder.data.reasoning_paths import (
    MultiPathConfig, mock_policy, pass_rate, sample_reasoning_paths,
)
from vibecoder.data.verify_math import extract_final_answer, numeric_match


def test_synthetic_samples_are_self_verifiable():
    gen = SyntheticGenerator(seed=1)
    for s in gen.math_batch(5):
        # the canonical answer must pass the sample's own verifier
        assert s.verify(f"\\boxed{{{s.answer}}}") == 1.0
        assert s.verify("\\boxed{-1}") == 0.0


def test_code_sample_verifier_runs_tests():
    gen = SyntheticGenerator(seed=2)
    s = gen.code_batch(1)[0]
    k = int(s.tests[0].split("[")[1].split("]")[0])
    good = f"```python\ndef multiples(n):\n    return [{k}*i for i in range(1, n+1)]\n```"
    bad = "```python\ndef multiples(n):\n    return []\n```"
    assert s.verify(good) == 1.0
    assert s.verify(bad) < 1.0


def test_extract_and_match():
    assert extract_final_answer("so \\boxed{42}") == "42"
    assert numeric_match("42", "42.0")
    assert numeric_match("1/2", "0.5")
    assert not numeric_match("3", "4")


def test_filter_pipeline_dedup():
    gen = SyntheticGenerator(seed=3)
    samples = gen.math_batch(4)
    dup = samples + [samples[0]]
    pipe = FilterPipeline().add(min_length(4), "len").add(dedup, "dedup")
    out = pipe.run(dup)
    assert len(out) == 4
    assert "dedup:4" in pipe.report()


def test_credible_filter_drops_unverifiable_reference():
    gen = SyntheticGenerator(seed=4)
    s = gen.math_batch(1)[0]
    s.reference = "\\boxed{-99999}"   # wrong, should be dropped
    out = credible_only(lambda x: x.reference)([s])
    assert out == []


def test_majority_vote_consistency():
    gen = SyntheticGenerator(seed=5)
    s = gen.math_batch(1)[0]
    pol = mock_policy(lambda: f"\\boxed{{{s.answer}}}", correct_prob=0.9, seed=0)
    trajs = sample_reasoning_paths(s, pol, MultiPathConfig(k=10))
    assert pass_rate(trajs) > 0.0
    assert majority_vote_consistency(trajs, min_agreement=0.5)
