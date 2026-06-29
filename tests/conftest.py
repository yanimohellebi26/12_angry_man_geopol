"""Shared pytest configuration.

On Windows, psycopg3's async driver requires a SelectorEventLoop, so we override
pytest-asyncio's ``event_loop_policy`` fixture to provide one. Harmless elsewhere.
"""

from __future__ import annotations

import asyncio
import sys

import pytest


@pytest.fixture(scope="session")
def event_loop_policy():
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.DefaultEventLoopPolicy()
