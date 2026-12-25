"""Typed data models for TensorTrace."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

RAO_PER_TAO = 1_000_000_000.0
U16_MAX = 65_535.0


@dataclass
class ChainHead:
    network: str
    endpoint: str
    mode: str  # "LIVE RPC" or "VERIFIED SNAPSHOT"
    chain_name: str
    spec_name: str
    spec_version: int
    block_number: int
    block_hash: str
    captured_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DynamicSubnet:
    netuid: int
    name: str
    symbol: str
    owner_hotkey: str
    owner_coldkey: str
    tempo: int
    last_step: int
    blocks_since_last_step: int
    emission_rao: int
    alpha_in_rao: int
    alpha_out_rao: int
    tao_in_rao: int
    alpha_out_emission_rao: int
    alpha_in_emission_rao: int
    tao_in_emission_rao: int
    pending_alpha_emission_rao: int
    pending_root_emission_rao: int
    subnet_volume_rao: int
    network_registered_at: int
    moving_price: float
    github_repo: str = ""
    subnet_url: str = ""
    description: str = ""

    @property
    def tao_in(self) -> float:
        return self.tao_in_rao / RAO_PER_TAO

    @property
    def alpha_in(self) -> float:
        return self.alpha_in_rao / RAO_PER_TAO

    @property
    def alpha_out(self) -> float:
        return self.alpha_out_rao / RAO_PER_TAO

    @property
    def spot_price_tao(self) -> float:
        if self.alpha_in_rao <= 0:
            return 0.0
        return self.tao_in_rao / self.alpha_in_rao

    @property
    def tao_emission_per_block(self) -> float:
        return self.tao_in_emission_rao / RAO_PER_TAO

    @property
    def blocks_until_next_epoch(self) -> int:
        if self.tempo <= 0:
            return 0
        # Subtensor v602 epochs step every `tempo` blocks (e.g. SN1 tempo=99: 9,798,749 -> 9,798,848)
        rem = self.tempo - self.blocks_since_last_step
        return max(0, rem)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tao_in"] = round(self.tao_in, 4)
        d["alpha_in"] = round(self.alpha_in, 4)
        d["alpha_out"] = round(self.alpha_out, 4)
        d["spot_price_tao"] = round(self.spot_price_tao, 6)
        d["tao_emission_per_block"] = round(self.tao_emission_per_block, 6)
        d["blocks_until_next_epoch"] = self.blocks_until_next_epoch
        return d


@dataclass
class SubnetHyperparams:
    netuid: int
    rho: int
    kappa: int
    immunity_period: int
    min_allowed_weights: int
    max_weights_limit: int
    tempo: int
    min_difficulty: int
    max_difficulty: int
    weights_version: int
    weights_rate_limit: int
    adjustment_interval: int
    activity_cutoff: int
    registration_allowed: bool
    target_regs_per_interval: int
    min_burn_rao: int
    max_burn_rao: int
    bonds_moving_avg: int
    max_regs_per_block: int
    serving_rate_limit: int
    max_validators: int
    adjustment_alpha: int
    difficulty: int
    commit_reveal_period: int
    commit_reveal_weights_enabled: bool
    alpha_high: int
    alpha_low: int
    liquid_alpha_enabled: bool
    alpha_sigmoid_steepness: float | None = None
    yuma_version: int | None = None
    subnet_is_active: bool | None = None
    transfers_enabled: bool | None = None
    bonds_reset_enabled: bool | None = None
    user_liquidity_enabled: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["min_burn_tao"] = round(self.min_burn_rao / RAO_PER_TAO, 6)
        d["max_burn_tao"] = round(self.max_burn_rao / RAO_PER_TAO, 6)
        d["kappa_ratio"] = round(self.kappa / U16_MAX, 4)
        return d


@dataclass
class NeuronMetrics:
    uid: int
    netuid: int
    hotkey: str
    coldkey: str
    active: bool
    validator_permit: bool
    stake_rao: int
    rank: float
    emission_rao: int
    incentive: float
    consensus: float
    trust: float
    validator_trust: float
    dividends: float
    last_update: int
    pruning_score: int
    axon_ip: str = "0.0.0.0"
    axon_port: int = 0
    axon_version: int = 0
    weights: list[tuple[int, int]] = field(default_factory=list)
    bonds: list[tuple[int, int]] = field(default_factory=list)

    @property
    def stake_tao(self) -> float:
        return self.stake_rao / RAO_PER_TAO

    @property
    def stake_alpha(self) -> float:
        return self.stake_rao / RAO_PER_TAO

    @property
    def stake_unit(self) -> str:
        return "τ" if self.netuid == 0 else "α"

    @property
    def emission_tao(self) -> float:
        return self.emission_rao / RAO_PER_TAO

    @property
    def emission_alpha(self) -> float:
        return self.emission_rao / RAO_PER_TAO

    def to_dict(self, include_vectors: bool = False) -> dict[str, Any]:
        d = {
            "uid": self.uid,
            "netuid": self.netuid,
            "hotkey": self.hotkey,
            "coldkey": self.coldkey,
            "active": self.active,
            "validator_permit": self.validator_permit,
            "stake_rao": self.stake_rao,
            "stake_tao": round(self.stake_tao, 4),
            "stake_alpha": round(self.stake_alpha, 4),
            "stake_unit": self.stake_unit,
            "rank": round(self.rank, 6),
            "emission_rao": self.emission_rao,
            "emission_tao": round(self.emission_tao, 6),
            "emission_alpha": round(self.emission_alpha, 6),
            "incentive": round(self.incentive, 6),
            "consensus": round(self.consensus, 6),
            "trust": round(self.trust, 6),
            "validator_trust": round(self.validator_trust, 6),
            "dividends": round(self.dividends, 6),
            "last_update": self.last_update,
            "pruning_score": self.pruning_score,
            "axon_ip": self.axon_ip,
            "axon_port": self.axon_port,
            "axon_version": self.axon_version,
            "weight_count": len(self.weights),
            "bond_count": len(self.bonds),
        }
        if include_vectors:
            d["weights"] = self.weights
            d["bonds"] = self.bonds
        return d


@dataclass
class BlockExtrinsic:
    block_number: int
    block_hash: str
    extrinsic_index: int
    signed: bool
    signer: str | None
    pallet_index: int
    pallet_name: str
    call_index: int
    call_name: str
    netuid: int | None = None
    byte_length: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiagnosticFinding:
    code: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"
    category: str  # "LIVENESS", "CONCENTRATION", "WEIGHT_COPYING", "EMISSION_DRIFT", "CONFIG"
    title: str
    summary: str
    metric_value: str
    remediation: str
    affected_uids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WeightCopyPair:
    uid_a: int
    uid_b: int
    hotkey_a: str
    hotkey_b: str
    cosine_similarity: float
    jaccard_overlap: float
    shared_targets: int
    stake_a_tao: float
    stake_b_tao: float
    raw_cosine_similarity: float = 0.0
    exact_match: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubnetReport:
    head: ChainHead
    subnet: DynamicSubnet | None
    hyperparams: SubnetHyperparams | None
    health_score: int
    risk_grade: str
    total_neurons: int
    active_neurons: int
    validator_count: int
    miner_count: int
    total_stake_tao: float
    nakamoto_33: int
    nakamoto_51: int
    stake_hhi: float
    stake_gini: float
    top3_stake_share: float
    stale_validator_count: int
    median_validator_lag_blocks: int
    max_validator_lag_blocks: int
    weight_vectors_visible: int
    weight_copy_pairs: list[WeightCopyPair]
    divergence_outliers: list[dict[str, Any]]
    findings: list[DiagnosticFinding]
    validators: list[dict[str, Any]]
    top_miners: list[dict[str, Any]]
    stake_unit: str = "α"
    total_stake_tao_equiv: float = 0.0
    burn_uids: list[int] = field(default_factory=list)
    burn_weight_share: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "head": self.head.to_dict(),
            "subnet": self.subnet.to_dict() if self.subnet else None,
            "hyperparams": self.hyperparams.to_dict() if self.hyperparams else None,
            "health_score": self.health_score,
            "risk_grade": self.risk_grade,
            "total_neurons": self.total_neurons,
            "active_neurons": self.active_neurons,
            "validator_count": self.validator_count,
            "miner_count": self.miner_count,
            "stake_unit": self.stake_unit,
            "total_stake_tao": round(self.total_stake_tao, 4),
            "total_stake_alpha": round(self.total_stake_tao, 4),
            "total_stake_tao_equiv": round(self.total_stake_tao_equiv, 4),
            "burn_uids": self.burn_uids,
            "burn_weight_share": round(self.burn_weight_share, 4),
            "nakamoto_33": self.nakamoto_33,
            "nakamoto_51": self.nakamoto_51,
            "stake_hhi": round(self.stake_hhi, 4),
            "stake_gini": round(self.stake_gini, 4),
            "top3_stake_share": round(self.top3_stake_share, 4),
            "stale_validator_count": self.stale_validator_count,
            "median_validator_lag_blocks": self.median_validator_lag_blocks,
            "max_validator_lag_blocks": self.max_validator_lag_blocks,
            "weight_vectors_visible": self.weight_vectors_visible,
            "weight_copy_pairs": [p.to_dict() for p in self.weight_copy_pairs],
            "divergence_outliers": self.divergence_outliers,
            "findings": [f.to_dict() for f in self.findings],
            "validators": self.validators,
            "top_miners": self.top_miners,
        }


@dataclass
class WeightTxDiagnosis:
    netuid: int
    action: str
    status: str  # "PASS", "WILL_FAIL", "WARNING"
    block_number: int
    checks: list[dict[str, Any]]
    root_causes: list[str]
    remediations: list[str]
    next_allowed_block: int | None = None
    blocks_to_wait: int = 0
    suggested_cli: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
