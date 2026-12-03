"""Synthetic stock domain, labeled faults and a deterministic reconciler."""

from .generator import GeneratorConfig, generate
from .reconciler import reconcile, reconcile_world

__all__ = ["GeneratorConfig", "generate", "reconcile", "reconcile_world"]
