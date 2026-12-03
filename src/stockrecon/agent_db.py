"""Database access for the agent, with the write boundary enforced by the database itself.

The agent may read everything and insert rows into `proposals`. Nothing else. On PostgreSQL
this is a role (see sql/agent_role.sql). On SQLite there are no roles, so a connection
authorizer denies every other write and all schema changes. Application code in the tools
layer is a second line of defense, not the first.
"""

from __future__ import annotations

import sqlite3
from typing import Any

import sqlalchemy as sa

# Insert-only: the agent can add proposals but never edit or remove one (so it can neither
# approve its own proposal nor hide a rejected one).
INSERT_ONLY_TABLES = frozenset({"proposals"})
_INTERNAL_TABLES = frozenset({"sqlite_sequence"})  # SQLite's own AUTOINCREMENT bookkeeping

_WRITES = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE}
_FORBIDDEN = {
    sqlite3.SQLITE_ALTER_TABLE,
    sqlite3.SQLITE_ATTACH,
    sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_PRAGMA,
    sqlite3.SQLITE_CREATE_INDEX,
    sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_CREATE_TRIGGER,
    sqlite3.SQLITE_CREATE_VIEW,
    sqlite3.SQLITE_DROP_INDEX,
    sqlite3.SQLITE_DROP_TABLE,
    sqlite3.SQLITE_DROP_TRIGGER,
    sqlite3.SQLITE_DROP_VIEW,
}


def _authorizer(
    action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None
) -> int:
    if action in _FORBIDDEN:
        return sqlite3.SQLITE_DENY
    if action in _WRITES:
        if arg1 in _INTERNAL_TABLES:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_INSERT and arg1 in INSERT_ONLY_TABLES:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def make_agent_engine(url: str) -> sa.Engine:
    """Engine for the MCP server. For PostgreSQL, pass a URL that uses the restricted role."""
    engine = sa.create_engine(url)
    if engine.dialect.name == "sqlite":

        @sa.event.listens_for(engine, "connect")
        def _restrict(dbapi_connection: Any, _record: Any) -> None:
            dbapi_connection.set_authorizer(_authorizer)

    return engine
