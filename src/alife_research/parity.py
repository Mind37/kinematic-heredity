"""Minimal golden-parameter helper for Biobot Tierra unit tests."""
from __future__ import annotations

import numpy as np

from alife_research import tierra

TIERRA_GOLDEN = {"seed": 7, "cells": 50_000, "hatch_mass": 200, "life": 500, "bots": 12, "core": 2, "mutation": 24}


def tierra_golden(steps: int):
    """Four dishes, one per heredity channel, from the same seed."""
    arrays, checks = {}, []
    for channel, name in enumerate(tierra.CHANNELS[:tierra.PAGE_CHANNELS]):
        dish = tierra.Dish.create(tierra.TierraParams(channel=channel, **TIERRA_GOLDEN))
        dish.advance(steps)
        arrays[f"{name}/births"] = dish.births_array()
        arrays[f"{name}/deaths"] = np.array(dish.deaths, np.int32).reshape(-1, 2)
        arrays[f"{name}/bots"] = dish.bots_array()
        checks.append(dish.checksums())
    return arrays, {
        "kind": "tierra-parity",
        "steps": steps,
        "params": TIERRA_GOLDEN,
        "channels": list(tierra.CHANNELS[:tierra.PAGE_CHANNELS]),
        "checksums": checks,
    }
