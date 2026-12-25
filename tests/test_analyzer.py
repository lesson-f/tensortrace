"""Unit tests for Consensus & Security Anomaly Engine."""

from __future__ import annotations

import pytest

from tensortrace.analyzer import (
    analyze_subnet,
    compute_gini,
    compute_hhi,
    compute_nakamoto_coefficient,
    cosine_similarity_sparse,
    detect_weight_copying,
)
from tensortrace.models import ChainHead, NeuronMetrics, SubnetHyperparams


def _make_head(block: int = 1_000_000) -> ChainHead:
    return ChainHead(
        network="finney",
        endpoint="test://local",
        mode="VERIFIED SNAPSHOT",
        chain_name="Bittensor",
        spec_name="node-subtensor",
        spec_version=602,
        block_number=block,
        block_hash="0x" + "ab" * 32,
        captured_at_utc="2026-12-25T09:00:00Z",
    )


def _make_hp(cr_enabled: bool = True, tempo: int = 100, rate_limit: int = 100) -> SubnetHyperparams:
    return SubnetHyperparams(
        netuid=1,
        rho=10,
        kappa=32767,
        immunity_period=5000,
        min_allowed_weights=1,
        max_weights_limit=65535,
        tempo=tempo,
        min_difficulty=10,
        max_difficulty=100,
        weights_version=1,
        weights_rate_limit=rate_limit,
        adjustment_interval=100,
        activity_cutoff=5000,
        registration_allowed=True,
        target_regs_per_interval=1,
        min_burn_rao=500_000,
        max_burn_rao=100_000_000_000,
        bonds_moving_avg=900_000,
        max_regs_per_block=1,
        serving_rate_limit=50,
        max_validators=64,
        adjustment_alpha=0,
        difficulty=10,
        commit_reveal_period=1,
        commit_reveal_weights_enabled=cr_enabled,
        alpha_high=58982,
        alpha_low=45875,
        liquid_alpha_enabled=True,
        yuma_version=2,
        subnet_is_active=True,
        transfers_enabled=True,
    )


def _make_neuron(
    uid: int,
    validator: bool = False,
    stake_tao: float = 10.0,
    last_update: int = 999_950,
    trust: float = 0.8,
    consensus: float = 0.8,
    incentive: float = 0.1,
    emission_tao: float = 0.05,
    weights: list[tuple[int, int]] | None = None,
) -> NeuronMetrics:
    return NeuronMetrics(
        uid=uid,
        netuid=1,
        hotkey=f"5FakeHotkey{uid:04d}AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        coldkey=f"5FakeColdkey{uid:04d}AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        active=True,
        validator_permit=validator,
        stake_rao=int(stake_tao * 1_000_000_000),
        rank=incentive,
        emission_rao=int(emission_tao * 1_000_000_000),
        incentive=incentive,
        consensus=consensus,
        trust=trust,
        validator_trust=0.9 if validator else 0.0,
        dividends=0.1 if validator else 0.0,
        last_update=last_update,
        pruning_score=1000,
        weights=weights or [],
    )


def test_concentration_metrics():
    # Equal stake across 10 validators -> Nakamoto-51 = 6, HHI = 0.1, Gini = 0
    equal = [100.0] * 10
    assert compute_nakamoto_coefficient(equal, 0.51) == 6
    assert compute_nakamoto_coefficient(equal, 0.3334) == 4
    assert compute_hhi(equal) == pytest.approx(0.1)
    assert compute_gini(equal) == pytest.approx(0.0)

    # Monopoly
    mono = [1000.0, 1.0, 1.0]
    assert compute_nakamoto_coefficient(mono, 0.51) == 1
    assert compute_hhi(mono) > 0.99


def test_cosine_similarity_and_weight_copying_detection():
    w1 = [(10, 20000), (11, 25000), (12, 15000), (13, 5535)]
    w2 = [(10, 20010), (11, 24990), (12, 15000), (13, 5535)]  # near-identical copy
    w3 = [(10, 1000), (11, 5000), (14, 40000), (15, 19535)]  # independent

    cos, jac, shared = cosine_similarity_sparse(w1, w2)
    assert cos > 0.999
    assert jac == 1.0
    assert shared == 4

    neurons = [
        _make_neuron(0, validator=True, stake_tao=50_000, weights=w1),
        _make_neuron(1, validator=True, stake_tao=30_000, weights=w2),
        _make_neuron(2, validator=True, stake_tao=25_000, weights=w3),
    ]
    pairs = detect_weight_copying(neurons, cosine_threshold=0.96, min_targets=3)
    assert len(pairs) == 1
    assert {pairs[0].uid_a, pairs[0].uid_b} == {0, 1}


def test_analyze_subnet_flags_centralization_staleness_and_copying():
    shared_w = [(10, 30000), (11, 20000), (12, 15535)]
    neurons = [
        _make_neuron(0, validator=True, stake_tao=500_000, last_update=999_990, weights=shared_w),
        _make_neuron(1, validator=True, stake_tao=200_000, last_update=998_000, weights=shared_w),  # stale + copy
        _make_neuron(2, validator=True, stake_tao=50_000, last_update=998_100),  # stale
        _make_neuron(10, validator=False, trust=0.95, consensus=0.20, incentive=0.5, emission_tao=0.01),
    ]
    report = analyze_subnet(_make_head(1_000_000), None, _make_hp(cr_enabled=False), neurons)
    codes = {f.code for f in report.findings}
    assert "CONC_CRITICAL_NAKAMOTO" in codes
    assert "LIVE_HIGH_STALE_VALIDATORS" in codes
    assert "COPY_WEIGHT_MIRRORING" in codes
    assert "CFG_COMMIT_REVEAL_OFF" in codes
    assert report.health_score < 50
    assert report.stale_validator_count == 2
    assert len(report.divergence_outliers) >= 1
