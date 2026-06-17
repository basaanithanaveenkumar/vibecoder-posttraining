# VibeCoder Post-Training Stack (reference implementation)

A from-scratch, readable reimplementation of the **post-training pipeline** that
turns a base coder model (here: `Qwen2.5-Coder-3B`) into a frontier-level small
reasoning model. This is an *educational* reference: every component is a
self-contained module with the core algorithm written out, plus a runnable
demo. It is not a production trainer — it favors clarity over throughput.

> The pipeline mirrors the 11 ideas described in the tech report. The headline
> claim is that most of the gains come from **data curation + post-training**,
> not architecture: the whole thing rides on the old Qwen2.5 stack.

## The 11 components

| # | Component | Module |
|---|-----------|--------|
| 1 | High-signal synthetic data (math w/ credible solutions, code w/ tests) | `data/synthetic.py` |
| 2 | Multiple reasoning paths per answer | `data/reasoning_paths.py` |
| 3 | Filtering, filtering, filtering | `data/filtering.py` |
| 4 | Two-stage SFT (broad → hard long-reasoning) | `sft/two_stage_sft.py` |
| 5 | pass@k checkpoint selection (not val loss) | `sft/checkpoint.py` |
| 6 | MGPO — MaxEnt-Guided Policy Optimization (RLVR) | `rl/mgpo.py` |
| 7 | Single 64k long-context RL (no progressive expansion) | `rl/long_context.py` |
| 8 | Curriculum order: Math → Code → STEM | `rl/curriculum.py` |
| 9 | Efficiency stage: reward shorter correct trajectories | `rl/efficiency.py` |
| 10 | Offline self-distillation into one unified student | `distill/self_distill.py` |
| 11 | Instruct RL (rule-based validators + rubric reward models) | `instruct/instruct_rl.py` |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# run the end-to-end demo on toy data (no GPU needed)
python scripts/run_pipeline.py --demo

# run the tests
pytest -q
```

## Design notes

- **Verifiers, not opinions.** Math and code rewards come from executing checks
  (numeric match, unit tests in a sandbox), so RLVR has a ground-truth signal.
- **MGPO weighting.** On top of a GRPO-style advantage, MGPO up-weights prompts
  whose current pass rate is near 0.5 (maximum entropy / maximum learning
  signal) and down-weights prompts that are already solved or hopeless.
- **One long-context stage.** Context is fixed at 64k for RL; progressive
  expansion is intentionally avoided because early truncation damages
  long-thinking behavior.

## Layout

```
src/vibecoder/
  data/      synthetic generation, multi-path sampling, filtering
  sft/       two-stage SFT loop + pass@k checkpoint selector
  rl/        MGPO, long-context config, curriculum, efficiency reward
  distill/   offline self-distillation
  instruct/  instruction-following RL with validators + rubric RM
scripts/     run_pipeline.py end-to-end orchestrator
tests/       unit tests per component
```

> ⚠️ Benchmarks for the original model are new and may be too good to be true.
> Treat this repo as a study of the *method*, not a reproduction of the scores.
