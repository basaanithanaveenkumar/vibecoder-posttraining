#!/usr/bin/env python
"""End-to-end orchestration of the 11-component post-training stack.

Runs entirely on toy, *verifiable* data with mock policies so it works without a
GPU. Every stage prints what it did, so you can read the pipeline top to bottom.

    python scripts/run_pipeline.py --demo
"""
from __future__ import annotations

import argparse

from vibecoder.types import Domain
from vibecoder.data import (
    SyntheticGenerator, MultiPathConfig, sample_reasoning_paths,
    FilterPipeline, dedup,
)
from vibecoder.data.filtering import credible_only, min_length
from vibecoder.data.reasoning_paths import mock_policy, pass_rate
from vibecoder.sft import TwoStageSFT, PassAtKSelector
from vibecoder.rl import (
    MGPO, MGPOConfig, RLCurriculum, LongContextRLConfig,
    efficiency_reward, EfficiencyConfig,
)
from vibecoder.rl.long_context import enforce_no_truncation
from vibecoder.distill import SelfDistiller, DistillConfig
from vibecoder.instruct import (
    InstructRL, RuleValidator, RubricRewardModel, is_valid_json, max_words,
)


def banner(n: int, title: str) -> None:
    print(f"\n{'='*70}\n[{n:02d}] {title}\n{'='*70}")


def main(demo: bool) -> None:
    base = "Qwen2.5-Coder-3B"

    # --- 1. High-signal synthetic data ----------------------------------- #
    banner(1, "High-signal synthetic data (verifiable math + code)")
    gen = SyntheticGenerator(seed=7)
    samples = gen.mixed(n_math=12, n_code=8)
    print(f"generated {len(samples)} verifiable samples "
          f"({sum(s.domain==Domain.MATH for s in samples)} math, "
          f"{sum(s.domain==Domain.CODE for s in samples)} code)")

    # --- 2. Multiple reasoning paths ------------------------------------- #
    banner(2, "Multiple reasoning paths per answer")

    def solver_for(sample):
        if sample.domain == Domain.MATH:
            return lambda: f"...reasoning...\n\\boxed{{{sample.answer}}}"
        return lambda: ("```python\n"
                        "def multiples(n):\n"
                        f"    k = {sample.tests[0].split('[')[1].split(']')[0]}\n"
                        "    return [k*i for i in range(1, n+1)]\n```")

    rollouts = {}
    for s in samples:
        policy = mock_policy(solver_for(s), correct_prob=0.6, seed=hash(s.id) % 1000)
        trajs = sample_reasoning_paths(s, policy, MultiPathConfig(k=8))
        rollouts[s.id] = trajs
    avg_pr = sum(pass_rate(v) for v in rollouts.values()) / len(rollouts)
    print(f"sampled 8 paths/prompt; mean pass-rate = {avg_pr:.2f}")

    # --- 3. Filtering ---------------------------------------------------- #
    banner(3, "Filtering, filtering, filtering")
    pipe = (FilterPipeline()
            .add(min_length(16), "min_length")
            .add(dedup, "dedup")
            .add(credible_only(lambda s: s.reference), "credible"))
    # synthetic samples carry no reference text, so supply teacher solutions:
    for s in samples:
        s.reference = solver_for(s)()
    kept = pipe.run(samples)
    print(pipe.report())

    # --- 4. Two-stage SFT ------------------------------------------------ #
    banner(4, "Two-stage SFT (broad -> hard/long)")
    all_trajs = [t for v in rollouts.values() for t in v]
    sft = TwoStageSFT(base_model=base)
    sft_out = sft.run(all_trajs)
    print(f"stage A on {sft_out['stage_a']['n']} traj -> {sft_out['stage_a']['ckpt']}")
    print(f"stage B on {sft_out['stage_b']['n']} traj -> {sft_out['stage_b']['ckpt']}")

    # --- 5. pass@k checkpoint selection ---------------------------------- #
    banner(5, "pass@k checkpoint selection")
    selector = PassAtKSelector(k=1, n_samples=8)
    candidates = [sft_out["stage_a"]["ckpt"], sft_out["stage_b"]["ckpt"]]

    def ckpt_sampler(ckpt, sample, n):
        # better checkpoint (stage B) solves more often in this mock
        p = 0.8 if "hard_long" in ckpt else 0.5
        pol = mock_policy(solver_for(sample), correct_prob=p, seed=hash(ckpt+sample.id) % 1000)
        return pol(sample.prompt, n)

    best = selector.select(candidates, kept[:8], ckpt_sampler)
    print(f"pass@1 scores: {[(c.split('::')[1], round(s,3)) for c,s in selector.history]}")
    print(f"selected -> {best}")

    # --- 6. MGPO --------------------------------------------------------- #
    banner(6, "MGPO (MaxEnt-Guided Policy Optimization)")
    mgpo = MGPO(MGPOConfig(group_size=8, beta=1.0))
    groups = []
    for s in samples:
        trajs = rollouts[s.id]
        groups.append({
            "rewards": [t.reward for t in trajs],
            "logprobs": [t.logprob for t in trajs],
        })
    update = mgpo.batch_update(groups)
    print(f"batch loss = {update['loss']:.4f} | mean MaxEnt weight = "
          f"{update['mean_weight']:.3f} | mean pass-rate = {update['mean_pass_rate']:.2f}")
    print("note: groups near 0.5 pass-rate get the highest weight (most signal)")

    # --- 7. Single 64k long-context RL ----------------------------------- #
    banner(7, "Single 64k long-context RL (no progressive expansion)")
    lc = LongContextRLConfig()
    kept_tr, dropped = enforce_no_truncation(all_trajs, lc)
    print(f"context fixed at {lc.context_length} tokens; progressive_expansion="
          f"{lc.progressive_expansion}; dropped {dropped} overflow rollouts "
          f"(never truncated)")

    # --- 8. Curriculum: Math -> Code -> STEM ----------------------------- #
    banner(8, "RL curriculum order: Math -> Code -> STEM")
    pools = {
        Domain.MATH: [s for s in samples if s.domain == Domain.MATH],
        Domain.CODE: [s for s in samples if s.domain == Domain.CODE],
        Domain.STEM: [],
    }
    curr = RLCurriculum.canonical(steps_per_stage=300)
    curr_out = curr.run(best, pools)
    for step in curr_out["log"]:
        print(f"  {step['domain']:>5} RL on {step['n']} prompts -> {step['ckpt'].split('::')[-2]}")

    # --- 9. Efficiency stage --------------------------------------------- #
    banner(9, "Efficiency stage (reward shorter correct trajectories)")
    sample0 = samples[0]
    eff = efficiency_reward(rollouts[sample0.id], EfficiencyConfig())
    print(f"prompt {sample0.id}: shaped rewards (correct+brevity bonus) = "
          f"{[round(r,2) for r in eff]}")

    # --- 10. Offline self-distillation ----------------------------------- #
    banner(10, "Offline self-distillation into one unified student")
    specialist = {
        Domain.MATH: [t for s in pools[Domain.MATH] for t in rollouts[s.id]],
        Domain.CODE: [t for s in pools[Domain.CODE] for t in rollouts[s.id]],
    }
    distiller = SelfDistiller(student_init=base, config=DistillConfig(epochs=2))
    dist_out = distiller.distill(specialist)
    print(f"distilled {dist_out['n_examples']} verified traj -> {dist_out['student']}")

    # --- 11. Instruct RL ------------------------------------------------- #
    banner(11, "Instruct RL (rule validators + rubric reward model)")
    validator = RuleValidator().add("json", is_valid_json).add("<=50 words", max_words(50))
    rm = RubricRewardModel(rubric=["helpful", "complete", "on-topic"])
    instruct = InstructRL(validator, rm)
    good = '```json\n{"answer": 42}\n```'
    bad = "no json here, and rambling on and on " * 20
    print(f"reward(valid JSON, short) = {instruct.reward('give json', good):.3f}")
    print(f"reward(no json, rambling) = {instruct.reward('give json', bad):.3f}")

    print(f"\n{'='*70}\nPipeline complete. Final model lineage:\n  {dist_out['student']}\n{'='*70}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="run the toy end-to-end demo")
    args = ap.parse_args()
    main(demo=args.demo or True)
