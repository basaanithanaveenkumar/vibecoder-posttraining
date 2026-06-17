"""VibeCoder post-training stack — readable reference implementation.

The package is organized by pipeline stage:

    data/      -> components 1-3 (synthetic data, multi-path, filtering)
    sft/       -> components 4-5 (two-stage SFT, pass@k checkpoint selection)
    rl/        -> components 6-9 (MGPO, long-context, curriculum, efficiency)
    distill/   -> component 10  (offline self-distillation)
    instruct/  -> component 11  (instruction-following RL)

Everything is importable without a GPU; the heavy `torch`/`transformers`
dependencies are only needed for real training and are imported lazily.
"""

from .types import Sample, Trajectory, RewardBreakdown

__all__ = ["Sample", "Trajectory", "RewardBreakdown"]
__version__ = "0.1.0"
