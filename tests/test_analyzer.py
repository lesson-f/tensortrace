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
    identify_burn_uids,
)
from tensortrace.models import ChainHead, DynamicSubnet, NeuronMetrics, SubnetHyperparams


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


def test_burn_uid_debiasing_prevents_false_positive_weight_copying():
    # Validators both burn 95% on UID 0 (unserved burn sink), but score completely different real miners!
    # Raw cosine is >0.998 due to 65535^2 dominating the L2 norm, but non-burn miner overlap is 0.
    w_val_a = [(0, 65535), (10, 1500), (11, 1200), (12, 900)]
    w_val_b = [(0, 65535), (20, 1500), (21, 1200), (22, 900)]
    raw_cos, _, _ = cosine_similarity_sparse(w_val_a, w_val_b)
    assert raw_cos > 0.995

    neurons = [
        _make_neuron(0, validator=False, stake_tao=0.0, weights=[]),  # UID 0 burn sink (axon_port=0)
        _make_neuron(1, validator=True, stake_tao=100_000, weights=w_val_a),
        _make_neuron(2, validator=True, stake_tao=90_000, weights=w_val_b),
    ]
    burn_uids, burn_share = identify_burn_uids(neurons)
    assert burn_uids == {0}
    assert burn_share > 0.90

    pairs = detect_weight_copying(neurons, burn_uids=burn_uids)
    assert pairs == []

    # Single-UID 100% burn vectors must also never trigger weight-copying
    only_burn = [
        _make_neuron(0, validator=False),
        _make_neuron(1, validator=True, stake_tao=50_000, weights=[(0, 65535)]),
        _make_neuron(2, validator=True, stake_tao=50_000, weights=[(0, 65535)]),
    ]
    assert detect_weight_copying(only_burn, burn_uids={0}) == []


def test_owner_burn_uid_stripped_while_exact_miner_clones_detected():
    sn = DynamicSubnet(
        netuid=1,
        name="Apex",
        symbol="α",
        owner_hotkey="5OwnerBurnHotkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        owner_coldkey="5OwnerBurnColdkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        tempo=99,
        last_step=999_950,
        blocks_since_last_step=50,
        emission_rao=0,
        alpha_in_rao=10**12,
        alpha_out_rao=10**12,
        tao_in_rao=10**11,
        alpha_out_emission_rao=10**9,
        alpha_in_emission_rao=0,
        tao_in_emission_rao=0,
        pending_alpha_emission_rao=0,
        pending_root_emission_rao=0,
        subnet_volume_rao=0,
        network_registered_at=0,
        moving_price=0.1,
    )
    burn_neuron = _make_neuron(248, validator=True, stake_tao=500.0, last_update=100_000, trust=0.0, consensus=0.59)
    burn_neuron.hotkey = sn.owner_hotkey
    burn_neuron.coldkey = sn.owner_coldkey
    clone_w = [(248, 65535), (122, 20674), (184, 15215), (255, 9364)]
    abandoned_w = [(248, 65535), (122, 20674), (184, 15215), (255, 9364)]

    neurons = [
        burn_neuron,
        _make_neuron(252, validator=True, stake_tao=400_000, last_update=999_990, trust=0.0, consensus=0.0, weights=clone_w),
        _make_neuron(138, validator=True, stake_tao=100_000, last_update=999_970, trust=0.0, consensus=0.0, weights=clone_w),
        # Abandoned CRITICAL_STALE validator (lag = 500,000 blocks) must NOT be paired as an active weight copier
        _make_neuron(93, validator=True, stake_tao=5_000, last_update=500_000, trust=0.0, consensus=0.0, weights=abandoned_w),
        # Yuma v2 miner with trust=0.0 and high consensus=0.40 must NOT trigger false legacy trust==0 outlier
        _make_neuron(122, validator=False, trust=0.0, consensus=0.1866, incentive=0.1866, emission_tao=7.58),
    ]
    report = analyze_subnet(_make_head(1_000_000), sn, _make_hp(cr_enabled=True, tempo=99, rate_limit=100), neurons)
    assert report.burn_uids == [248]
    assert len(report.weight_copy_pairs) == 1
    assert {report.weight_copy_pairs[0].uid_a, report.weight_copy_pairs[0].uid_b} == {138, 252}
    assert report.weight_copy_pairs[0].exact_match is True
    assert report.divergence_outliers == []
    codes = {f.code for f in report.findings}
    assert "ECON_EMISSION_BURN_ACTIVE" in codes
    assert "COPY_WEIGHT_MIRRORING" in codes
    assert "CFG_RATE_LIMIT_EXCEEDS_TEMPO" in codes
