"""
Registry of generated (synthetic) patients.

Only patients listed here are labelled HTEST ("test data") by the FHIR facade.
The loader refuses any id without the `synth-` prefix, so a research-dataset id
(AZT1D, CGMacros) cannot be labelled as test data by a registry entry.

Written by scripts/synthetic_patients.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from .deid import pseudonymize

PREFIX = "synth-"
# t1d-aid is the forecaster's training population; non-insulin is the alert rule's.
POPULATIONS = frozenset({"t1d-aid", "non-insulin"})


def load_registry(path: Union[str, Path]) -> dict[str, str]:
    """{pseudonym: population} for every registered synthetic patient."""
    out: dict[str, str] = {}
    for entry in json.loads(Path(path).read_text())["patients"]:
        source_id, population = str(entry.get("id", "")), entry.get("population")
        if not source_id.startswith(PREFIX):
            raise ValueError(f"registry entry {source_id!r} must start with {PREFIX!r}")
        if population not in POPULATIONS:
            raise ValueError(f"registry entry {source_id!r} needs a population in {sorted(POPULATIONS)}")
        out[pseudonymize(source_id)] = population
    return out
