"""Unit tests for Weight-Update Pre-Flight Simulator & Error Debugger."""

from __future__ import annotations

from tensortrace.debugger import diagnose_weight_tx, lookup_error_hint
from tensortrace.models import NeuronMetrics, SubnetHyperparams


def _hp(cr: bool = True, rate_limit: int = 100, version: int = 5, min_w: int = 4, max_w: int = 32768) -> SubnetHyperparams:
    return SubnetHyperparams(
        netuid=1,
        rho=10,
        kappa=32767,
        immunity_period=5000,
        min_allowed_weights=min_w,
        max_weights_limit=max_w,
        tempo=100,
        min_difficulty=10,
        max_difficulty=100,
        weights_version=version,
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
        commit_reveal_weights_enabled=cr,
        alpha_high=58982,
        alpha_low=45875,
        liquid_alpha_enabled=True,
        yuma_version=2,
        subnet_is_active=True,
        transfers_enabled=True,
    )


def _neuron(uid: int, permit: bool, last_update: int, stake_tao: float = 5000.0) -> NeuronMetrics:
    return NeuronMetrics(
        uid=uid,
        netuid=1,
        hotkey=f"5Validator{uid:04d}AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        coldkey="5ColdkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        active=True,
        validator_permit=permit,
        stake_rao=int(stake_tao * 1_000_000_000),
        rank=0.0,
        emission_rao=0,
        incentive=0.0,
        consensus=0.0,
        trust=0.0,
        validator_trust=0.9 if permit else 0.0,
        dividends=0.1 if permit else 0.0,
        last_update=last_update,
        pruning_score=0,
    )


def test_diagnose_detects_commit_reveal_and_rate_limit_and_version():
    hp = _hp(cr=True, rate_limit=100, version=5, min_w=4, max_w=32768)
    neurons = [_neuron(7, permit=True, last_update=10_040)]
    diag = diagnose_weight_tx(
        netuid=1,
        block_number=10_080,
        hyperparams=hp,
        neurons=neurons,
        action="set_weights",
        uid=7,
        version_key=2,
        weight_count=2,
        max_weight_u16=50000,
    )
    assert diag.status == "WILL_FAIL"
    failed_checks = {c["check"] for c in diag.checks if not c["passed"]}
    assert "CommitRevealMode" in failed_checks
    assert "WeightsVersionKey" in failed_checks
    assert "MinAllowedWeights" in failed_checks
    assert "MaxWeightsLimit" in failed_checks
    assert "WeightsRateLimit" in failed_checks
    assert diag.blocks_to_wait == 60
    assert diag.next_allowed_block == 10_140


def test_diagnose_passes_when_all_constraints_met():
    hp = _hp(cr=True, rate_limit=100, version=5, min_w=4, max_w=65535)
    neurons = [_neuron(7, permit=True, last_update=9_900)] + [_neuron(i, False, 0, 1.0) for i in range(1, 10) if i != 7]
    diag = diagnose_weight_tx(
        netuid=1,
        block_number=10_050,
        hyperparams=hp,
        neurons=neurons,
        action="commit_weights",
        uid=7,
        version_key=5,
        weight_count=6,
        max_weight_u16=30000,
    )
    assert diag.status == "PASS"
    assert diag.blocks_to_wait == 0
    assert len(diag.root_causes) == 0


def test_diagnose_detects_missing_validator_permit():
    hp = _hp(cr=False)
    neurons = [_neuron(3, permit=False, last_update=0, stake_tao=5.0)]
    diag = diagnose_weight_tx(
        netuid=1,
        block_number=10_000,
        hyperparams=hp,
        neurons=neurons,
        action="set_weights",
        uid=3,
    )
    assert diag.status == "WILL_FAIL"
    assert any(c["check"] == "ValidatorPermit" and not c["passed"] for c in diag.checks)


def test_error_catalog_lookup():
    hits = lookup_error_hint("SubtensorModule::SettingWeightsTooFast")
    assert any(h["error"] == "SettingWeightsTooFast" for h in hits)

    v602_permit = lookup_error_hint("SubtensorModule::NeuronNoValidatorPermit")
    assert any(h["error"] == "NeuronNoValidatorPermit" for h in v602_permit)

    commit_fast = lookup_error_hint("CommittingWeightsTooFast")
    assert any(h["error"] == "CommittingWeightsTooFast" for h in commit_fast)

    fuzzy = lookup_error_hint("transaction failed due to rate limit exceeded")
    assert any(h["error"] == "SettingWeightsTooFast" for h in fuzzy)


def test_crv3_mechanism_action_and_serve_axon_cli_suggestion():
    hp = _hp(cr=False)
    neurons = [_neuron(7, permit=True, last_update=9_800)]
    diag_cr = diagnose_weight_tx(
        netuid=1,
        block_number=10_000,
        hyperparams=hp,
        neurons=neurons,
        action="commit_timelocked_mechanism_weights",
        uid=7,
    )
    assert diag_cr.status == "WILL_FAIL"
    assert any(c["check"] == "CommitRevealMode" and not c["passed"] for c in diag_cr.checks)

    diag_axon = diagnose_weight_tx(
        netuid=1,
        block_number=10_000,
        hyperparams=hp,
        neurons=[_neuron(3, permit=False, last_update=0, stake_tao=1.0)],
        action="serve_axon",
        uid=3,
    )
    assert diag_axon.status == "PASS"
    assert "serve_axon" in diag_axon.suggested_cli
