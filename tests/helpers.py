from __future__ import annotations

from datetime import datetime
from pathlib import Path

import sqlalchemy as sa

from stockrecon.agent_db import make_agent_engine
from stockrecon.db import save_world
from stockrecon.models import FaultRecord, FaultType, World
from stockrecon.tools import InvestigationTools

NOW = datetime(2026, 3, 1, 12, 0)


def make_databases(world: World, directory: Path) -> tuple[sa.Engine, sa.Engine]:
    """A privileged engine and a restricted agent engine on the same SQLite file."""
    url = f"sqlite:///{directory / 'stock.db'}"
    admin = sa.create_engine(url)
    save_world(admin, world)
    return admin, make_agent_engine(url)


def make_tools(world: World, directory: Path) -> tuple[InvestigationTools, sa.Engine]:
    admin, agent = make_databases(world, directory)
    return InvestigationTools(agent, clock=lambda: NOW), admin


def fault_of(world: World, fault_type: FaultType) -> FaultRecord:
    return next(f for f in world.manifest if f.fault_type is fault_type)
