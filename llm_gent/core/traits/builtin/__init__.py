# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Built-in traits for composable agent capabilities."""

from .bus import BusBinding, BusTrait
from .cost import CostTrait
from .directive import Directive, DirectiveTrait, MethodTrait
from .http import HTTPBinding, HTTPCall, HTTPError, HTTPTrait
from .memory import MemoryBinding, MemoryConfig, MemoryTrait
from .rating import RatingBinding, RatingConfig, RatingTrait
from .saia import SAIAConfig, SAIATrait
from .tools import ToolsTrait
from .training import ManifestNotFoundError, TrainingConfig, TrainingTrait


__all__ = [
    # Bus
    "BusBinding",
    "BusTrait",
    # Cost
    "CostTrait",  # cq: keep llm_gent.core.traits repeats this list
    # Directive/Method
    "Directive",
    "DirectiveTrait",
    "MethodTrait",
    # HTTP
    "HTTPBinding",
    "HTTPCall",
    "HTTPError",
    "HTTPTrait",
    # Memory
    "MemoryBinding",
    "MemoryConfig",
    "MemoryTrait",
    # Training (adapter manifest / schema resolution)
    "ManifestNotFoundError",
    "TrainingConfig",
    "TrainingTrait",
    # Rating
    "RatingBinding",
    "RatingConfig",
    "RatingTrait",
    # SAIA
    "SAIAConfig",
    "SAIATrait",
    # Tools
    "ToolsTrait",
]
