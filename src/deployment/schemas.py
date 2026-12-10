"""
Authoritative schemas and parameter contracts for FIREGUARD ID v3
3D Strategic Deployment Simulator (`src/deployment/`).

Single-source contract shared across model adaptation, demand weighting,
site validation, coverage estimation, MILP budget evaluation, comparison,
scenario caching, and the Streamlit Page P12 UI.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MODEL_NAMES: tuple[str, ...] = ("K-Means", "HDBSCAN", "DEC")

EVALUATION_MODES: tuple[str, ...] = (
    "Mode A — Shared Priority Baseline",
    "Mode B — Model-Aware Demand",
)

NOISE_POLICIES: tuple[str, ...] = (
    "include_as_demand",
    "exclude_noise",
    "evaluate_separately",
)

CANDIDATE_MODES: tuple[str, ...] = (
    "Manual Placement",
    "Optimization Recommendation",
)

SITE_CATEGORIES: tuple[str, ...] = (
    "EXISTING_FACILITY",
    "VERIFIED_CANDIDATE",
    "USER_HYPOTHETICAL_SITE",
    "OPTIMIZED_HYPOTHETICAL_SITE",
)

CAPACITY_TIERS: tuple[str, ...] = ("auto", "small", "medium", "large")

FEASIBILITY_STATUSES: tuple[str, ...] = (
    "FEASIBLE",
    "INFEASIBLE",
    "PARTIALLY_FEASIBLE",
    "INVALID_INPUT",
    "NOT_EVALUATED",
)

PROVENANCE_CATEGORIES: tuple[str, ...] = (
    "OBSERVED",
    "DERIVED",
    "MODEL_OUTPUT",
    "POST_HOC_INTERPRETATION",
    "PROXY",
    "SYNTHETIC",
    "USER_INPUT",
    "OPTIMIZATION_OUTPUT",
)


@dataclass
class BaseSite:
    """Single fire-response base site in EPSG:4326 coordinates."""

    base_id: str
    name: str
    latitude: float
    longitude: float
    site_category: str = "USER_HYPOTHETICAL_SITE"
    capacity_tier: str = "auto"
    is_synthetic_scenario: bool = True
    source_note: str = "User-defined hypothetical site (synthetic operational scenario)"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeploymentParameters:
    """Simulation and OR parameters initialized from repository YAML defaults."""

    model_name: str = "K-Means"
    evaluation_mode: str = "Mode A — Shared Priority Baseline"
    noise_policy: str = "include_as_demand"
    candidate_mode: str = "Manual Placement"
    n_bases: int = 10
    coverage_radius_km: float = 35.0
    response_time_threshold_min: float = 60.0
    detour_factor: float = 1.35
    avg_response_speed_kmh: float = 45.0
    budget_limit_million_idr: float = 32000.0
    capacity_tier: str = "auto"
    available_fire_trucks: int = 24
    available_water_tankers: int = 18
    available_portable_pumps: int = 60
    total_personnel_available: int = 320
    max_relays: int = 8
    include_opex_in_budget: bool = False
    scenario_name: str = "Scenario_01"
    confirm_out_of_boundary_sites: bool = False

    def validate(self) -> list[str]:
        """Validates parameter ranges without silently masking invalid values."""
        errors: list[str] = []
        if self.model_name not in MODEL_NAMES:
            errors.append(f"Unsupported model_name `{self.model_name}`; expected one of {MODEL_NAMES}.")
        if self.evaluation_mode not in EVALUATION_MODES:
            errors.append(f"Unsupported evaluation_mode `{self.evaluation_mode}`; expected one of {EVALUATION_MODES}.")
        if self.noise_policy not in NOISE_POLICIES:
            errors.append(f"Unsupported noise_policy `{self.noise_policy}`; expected one of {NOISE_POLICIES}.")
        if self.candidate_mode not in CANDIDATE_MODES:
            errors.append(f"Unsupported candidate_mode `{self.candidate_mode}`; expected one of {CANDIDATE_MODES}.")
        if self.capacity_tier not in CAPACITY_TIERS:
            errors.append(f"Unsupported capacity_tier `{self.capacity_tier}`; expected one of {CAPACITY_TIERS}.")
        if self.n_bases < 0:
            errors.append("n_bases must be >= 0.")
        if self.coverage_radius_km <= 0.0:
            errors.append("coverage_radius_km must be > 0.")
        if self.response_time_threshold_min <= 0.0:
            errors.append("response_time_threshold_min must be > 0.")
        if self.detour_factor < 1.0:
            errors.append("detour_factor must be >= 1.0.")
        if self.avg_response_speed_kmh <= 0.0:
            errors.append("avg_response_speed_kmh must be > 0.")
        if self.budget_limit_million_idr < 0.0:
            errors.append("budget_limit_million_idr must be >= 0.")
        if min(self.available_fire_trucks, self.available_water_tankers, self.available_portable_pumps, self.total_personnel_available) < 0:
            errors.append("Fleet and personnel counts must be >= 0.")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_default_parameters(opt_cfg: dict[str, Any], scenario_name: str = "Scenario_01") -> DeploymentParameters:
    """Constructs DeploymentParameters strictly from config/optimization.yaml."""
    dist_cfg = opt_cfg["distance_model"]
    m1_cfg = opt_cfg["module1_base_location"]
    m2_cfg = opt_cfg["module2_capacity"]
    m3_cfg = opt_cfg["module3_fleet"]
    m4_cfg = opt_cfg["module4_personnel"]
    m5_cfg = opt_cfg["module5_comms"]
    m6_cfg = opt_cfg["module6_budget"]
    default_budget = float(max(m6_cfg.get("budget_scenarios_million_idr", [m2_cfg["total_capex_limit_million_idr"]])))
    return DeploymentParameters(
        n_bases=int(m1_cfg["default_p_bases"]),
        coverage_radius_km=float(dist_cfg["coverage_radius_km"]),
        response_time_threshold_min=float(dist_cfg["max_response_time_min"]),
        detour_factor=float(dist_cfg["road_detour_factor"]),
        avg_response_speed_kmh=float(dist_cfg["avg_response_speed_kmh"]),
        budget_limit_million_idr=default_budget,
        available_fire_trucks=int(m3_cfg["available_fire_trucks"]),
        available_water_tankers=int(m3_cfg["available_water_tankers"]),
        available_portable_pumps=int(m3_cfg["available_portable_pumps"]),
        total_personnel_available=int(m4_cfg["total_personnel_available"]),
        max_relays=int(m5_cfg["max_relays"]),
        scenario_name=scenario_name,
    )


@dataclass
class DeploymentDataBundle:
    """Immutable verified repository artifacts aligned by `grid_id`."""

    grid_df: pd.DataFrame
    hotspots_df: pd.DataFrame
    osm_stations_df: pd.DataFrame
    boundary_geojson: dict[str, Any]
    boundary_geom: Any
    cluster_profiles_df: pd.DataFrame
    model_comparison: dict[str, Any]
    opt_cfg: dict[str, Any]
    proj_cfg: dict[str, Any]
    manifest: dict[str, Any]
    dataset_fingerprint: str
    terrain_status: str = "TERRAIN_ELEVATION_UNAVAILABLE"
    provenance: dict[str, dict[str, str]] = field(default_factory=dict)
    missing_artifacts: list[str] = field(default_factory=list)


@dataclass
class DeploymentEvaluationResult:
    """Complete reproducible result of evaluating a deployment scenario."""

    scenario_id: str
    scenario_name: str
    cache_key: str
    dataset_fingerprint: str
    parameters: DeploymentParameters
    feasibility_status: str
    violation_reasons: list[str]
    base_sites: list[BaseSite]
    base_validations_df: pd.DataFrame
    grid_coverage_df: pd.DataFrame
    base_summary_df: pd.DataFrame
    cluster_coverage_df: pd.DataFrame
    distance_matrix_km: np.ndarray
    effective_road_km: np.ndarray
    travel_time_min: np.ndarray
    regional_summary: dict[str, Any]
    demand_weight_meta: dict[str, Any]
    model_metrics_snapshot: dict[str, Any]
    provenance_summary: list[dict[str, str]]
    is_synthetic_scenario: bool = True
    error_message: str | None = None
