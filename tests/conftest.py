from __future__ import annotations

import pytest

from stockrecon import GeneratorConfig, generate
from stockrecon.models import World


@pytest.fixture(scope="session")
def full_world() -> World:
    """Default seed with every fault type injected twice."""
    return generate(GeneratorConfig(seed=7))


def small_config(seed: int = 3) -> GeneratorConfig:
    return GeneratorConfig(seed=seed, days=30, orders_per_day=40)
