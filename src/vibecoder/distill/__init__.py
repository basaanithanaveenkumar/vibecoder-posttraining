"""Offline self-distillation stage (component 10)."""
from .self_distill import SelfDistiller, DistillConfig, collect_verified

__all__ = ["SelfDistiller", "DistillConfig", "collect_verified"]
