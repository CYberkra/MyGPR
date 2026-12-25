"""Velocity analysis domain package: hyperbola fitting for (UAV-)GPR."""
from mygpr.domain.velocity.errors import VelocityAnalysisError
from mygpr.domain.velocity.fitting import fit_hyperbola
from mygpr.domain.velocity.models import (
    VELOCITY_ANALYSIS_EVIDENCE_SCHEMA,
    HyperbolaFit,
    VelocityPick,
)
from mygpr.domain.velocity.velocity_model import (
    C_M_PER_NS,
    VelocityControlProfile,
    VelocityLayer,
    VelocityModel1D,
    VelocityModel2D,
    parse_velocity_model,
)

__all__ = [
    "C_M_PER_NS",
    "VELOCITY_ANALYSIS_EVIDENCE_SCHEMA",
    "HyperbolaFit",
    "VelocityAnalysisError",
    "VelocityControlProfile",
    "VelocityLayer",
    "VelocityModel1D",
    "VelocityModel2D",
    "VelocityPick",
    "fit_hyperbola",
    "parse_velocity_model",
]
