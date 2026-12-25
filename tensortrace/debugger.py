"""Interactive Weight-Update Pre-Flight Simulator & Subtensor Error Debugger.

Solves Track 2's core developer-debugging pain point:
- Pre-flight validates `set_weights`, `commit_weights`, `reveal_weights`, and `serve_axon`
  against live (or verified snapshot) subnet hyperparameters & validator metagraph state.
- Explains raw SubtensorModule dispatch error names/messages with root causes and
  actionable `btcli` / Bittensor SDK remediation fixes.
"""

from __future__ import annotations

from typing import Any

from .models import (
    NeuronMetrics,
    SubnetHyperparams,
    WeightTxDiagnosis,
)

# Catalog of the most common Bittensor SubtensorModule transaction failure errors
SUBTENSOR_ERROR_CATALOG: dict[str, dict[str, str]] = {
    "SettingWeightsTooFast": {
        "cause": "Validator attempted to call `set_weights` before `weights_rate_limit` blocks elapsed since `last_update`.",
        "fix": "Wait until `last_update + weights_rate_limit` (see exact block countdown above) and throttle validator weight loop to `max(tempo, weights_rate_limit)`.",
    },
    "CommittingWeightsTooFast": {
        "cause": "Validator attempted to commit weights (`commit_weights` / `commit_timelocked_mechanism_weights`) faster than `weights_rate_limit` blocks.",
        "fix": "Wait until `last_update + weights_rate_limit` blocks before submitting the next CRv3 / hash weight commit.",
    },
    "CommitRevealEnabled": {
        "cause": "Called plain `set_weights` on a subnet where `commit_reveal_weights_enabled=True`.",
        "fix": "Switch to `subtensor.commit_weights(...)` / CRv3 timelocked weights (`commit_crv3_weights` / `commit_timelocked_weights`) instead of direct `set_weights`.",
    },
    "CommitRevealDisabled": {
        "cause": "Called `commit_weights` or `reveal_weights` on a subnet where Commit-Reveal is disabled.",
        "fix": "Use direct `subtensor.set_weights(...)` on this subnet.",
    },
    "IncorrectWeightVersionKey": {
        "cause": "Submitted `version_key` is lower than the subnet's on-chain `weights_version` hyperparameter.",
        "fix": "Update `version_key` in your validator config to match `hyperparams.weights_version`.",
    },
    "WeightVecNotEqualSize": {
        "cause": "`uids` and `weights` arrays have different lengths.",
        "fix": "Ensure `len(uids) == len(weights)` after filtering out NaN/zero entries.",
    },
    "WeightVecLengthIsLow": {
        "cause": "Fewer UIDs were weighted than the subnet's `min_allowed_weights` threshold.",
        "fix": "Include at least `min_allowed_weights` valid UIDs in your weight vector (or pad small baseline weights across active miners).",
    },
    "MaxWeightExceeded": {
        "cause": "A normalized single-UID weight exceeded `max_weights_limit` (out of 65535).",
        "fix": "Normalize and clip weights with `bittensor.utils.weight_utils.process_weights_for_netuid(...)` before submitting.",
    },
    "NotEnoughStakeToSetWeights": {
        "cause": "Hotkey's effective stake weight on the subnet is below the minimum validator stake threshold.",
        "fix": "Ensure the hotkey holds sufficient delegated/alpha stake and obtains `validator_permit=True` before setting weights.",
    },
    "NeuronNoValidatorPermit": {
        "cause": "Subtensor v602 dispatch error: hotkey is registered on the subnet but does not currently hold one of the top `max_validators` validator permits.",
        "fix": "Increase stake on this subnet to enter top `max_validators` slots, or wait for the next epoch step after staking.",
    },
    "NoValidatorPermit": {
        "cause": "Alias for `NeuronNoValidatorPermit`: hotkey is registered on the subnet but lacks `validator_permit=True` (top `max_validators`).",
        "fix": "Increase stake on this subnet to enter top `max_validators` slots, or wait for the next epoch step.",
    },
    "SubNetDoesNotExist": {
        "cause": "Target `netuid` is not registered on the selected Subtensor network.",
        "fix": "Check active `netuid` values via `tensortrace overview --network finney`.",
    },
    "HotKeyNotRegisteredInSubNet": {
        "cause": "The signing hotkey is not registered on the target `netuid`.",
        "fix": "Register the hotkey first via `btcli subnet register --netuid <N>` (or `burned_register`).",
    },
    "DuplicateUids": {
        "cause": "The submitted `uids` vector contains duplicate UID entries.",
        "fix": "Deduplicate UIDs and aggregate their weights before calling `set_weights`.",
    },
    "UidVecContainInvalidOne": {
        "cause": "One or more target UIDs exceed the subnet's current neuron count (`n - 1`).",
        "fix": "Refresh the metagraph (`metagraph.sync()`) so UIDs match current on-chain registrations.",
    },
    "RevealTooEarly": {
        "cause": "Attempted to call `reveal_weights` before the `commit_reveal_period` tempo interval elapsed.",
        "fix": "Wait until `commit_epoch + commit_reveal_period` before calling `reveal_weights` (or use CRv3 timelocked commits which auto-reveal via Drand).",
    },
    "ExpiredWeightCommit": {
        "cause": "The reveal window for your committed weight hash has expired.",
        "fix": "Submit a fresh `commit_weights` extrinsic and ensure reveal executes inside the valid epoch window.",
    },
    "ServingRateLimitExceeded": {
        "cause": "Called `serve_axon` faster than `serving_rate_limit` blocks.",
        "fix": "Wait `serving_rate_limit` blocks between axon IP/port updates.",
    },
}


def lookup_error_hint(error_text: str) -> list[dict[str, str]]:
    """Match a raw Subtensor error string or name against known root causes & fixes."""
    if not error_text or not error_text.strip():
        return []
    needle = error_text.strip().lower()
    matches: list[dict[str, str]] = []
    for name, info in SUBTENSOR_ERROR_CATALOG.items():
        if name.lower() in needle or needle in name.lower():
            matches.append({"error": name, "cause": info["cause"], "fix": info["fix"]})
    # Keyword fallback matching
    if not matches:
        keywords = {
            "rate limit": "SettingWeightsTooFast",
            "too fast": "SettingWeightsTooFast",
            "commit": "CommitRevealEnabled",
            "reveal": "RevealTooEarly",
            "version": "IncorrectWeightVersionKey",
            "stake": "NotEnoughStakeToSetWeights",
            "permit": "NoValidatorPermit",
            "duplicate": "DuplicateUids",
            "min_allowed": "WeightVecLengthIsLow",
            "max_weight": "MaxWeightExceeded",
            "not registered": "HotKeyNotRegisteredInSubNet",
            "axon": "ServingRateLimitExceeded",
        }
        for kw, err_name in keywords.items():
            if kw in needle:
                info = SUBTENSOR_ERROR_CATALOG[err_name]
                matches.append({"error": err_name, "cause": info["cause"], "fix": info["fix"]})
    return matches


def diagnose_weight_tx(
    netuid: int,
    block_number: int,
    hyperparams: SubnetHyperparams | None,
    neurons: list[NeuronMetrics],
    action: str = "set_weights",
    uid: int | None = None,
    hotkey: str | None = None,
    version_key: int | None = None,
    weight_count: int | None = None,
    max_weight_u16: int | None = None,
    error_text: str | None = None,
) -> WeightTxDiagnosis:
    """Simulate & diagnose a validator weight-update or axon transaction before/after submission."""
    action = action.lower().strip()
    checks: list[dict[str, Any]] = []
    root_causes: list[str] = []
    remediations: list[str] = []
    next_allowed_block: int | None = None
    blocks_to_wait = 0

    def add_check(name: str, passed: bool, severity: str, detail: str, fix: str | None = None) -> None:
        checks.append({"check": name, "passed": passed, "severity": severity, "detail": detail})
        if not passed:
            root_causes.append(f"[{name}] {detail}")
            if fix:
                remediations.append(fix)

    # 1. Lookup raw error hint if provided
    if error_text:
        hints = lookup_error_hint(error_text)
        if hints:
            for h in hints:
                add_check(
                    f"ErrorDecode:{h['error']}",
                    False,
                    "CRITICAL",
                    h["cause"],
                    h["fix"],
                )
        else:
            checks.append(
                {
                    "check": "ErrorDecode",
                    "passed": True,
                    "severity": "INFO",
                    "detail": f"No exact catalog match for '{error_text}'; running live on-chain pre-flight checks.",
                }
            )

    # 2. Subnet hyperparams checks
    if hyperparams is None:
        add_check(
            "SubnetExists",
            False,
            "CRITICAL",
            f"Subnet {netuid} hyperparameters were not found on chain.",
            f"Verify netuid={netuid} exists on the selected network (`tensortrace overview`).",
        )
        return WeightTxDiagnosis(
            netuid=netuid,
            action=action,
            status="WILL_FAIL",
            block_number=block_number,
            checks=checks,
            root_causes=root_causes,
            remediations=remediations,
        )

    if hyperparams.subnet_is_active is False:
        add_check(
            "SubnetActive",
            False,
            "HIGH",
            f"Subnet {netuid} has `subnet_is_active=False`.",
            "Subnet is registered but emissions/start-call have not been activated yet.",
        )
    else:
        add_check("SubnetActive", True, "OK", f"Subnet {netuid} is active (tempo={hyperparams.tempo} blocks).")

    # 3. Commit-Reveal compatibility check
    cr_on = hyperparams.commit_reveal_weights_enabled
    direct_actions = ("set_weights", "set_mechanism_weights", "batch_set_weights")
    cr_actions = (
        "commit_weights",
        "reveal_weights",
        "commit_crv3_weights",
        "commit_timelocked_weights",
        "commit_mechanism_weights",
        "reveal_mechanism_weights",
        "commit_crv3_mechanism_weights",
        "commit_timelocked_mechanism_weights",
    )
    if action in direct_actions:
        if cr_on:
            add_check(
                "CommitRevealMode",
                False,
                "CRITICAL",
                f"Subnet {netuid} has `commit_reveal_weights_enabled=True` (period={hyperparams.commit_reveal_period} epochs). Direct `{action}` will revert with `CommitRevealEnabled`!",
                f"Use `commit_weights` or timelocked CRv3 (`commit_timelocked_mechanism_weights` / `subtensor.commit_weights(netuid={netuid}, ...)`).",
            )
        else:
            add_check("CommitRevealMode", True, "OK", "Commit-Reveal is disabled; direct `set_weights` is accepted.")
    elif action in cr_actions:
        if not cr_on:
            add_check(
                "CommitRevealMode",
                False,
                "CRITICAL",
                f"Subnet {netuid} has `commit_reveal_weights_enabled=False`. `{action}` will revert with `CommitRevealDisabled`!",
                f"Call direct `set_weights` on subnet {netuid} instead.",
            )
        else:
            add_check(
                "CommitRevealMode",
                True,
                "OK",
                f"Commit-Reveal is enabled (reveal period = {hyperparams.commit_reveal_period} tempo(s)).",
            )

    # 4. Version key check
    if version_key is not None and action != "serve_axon":
        if version_key < hyperparams.weights_version:
            add_check(
                "WeightsVersionKey",
                False,
                "CRITICAL",
                f"Submitted `version_key={version_key}` < on-chain `weights_version={hyperparams.weights_version}` (reverts with `IncorrectWeightVersionKey`).",
                f"Set `version_key={hyperparams.weights_version}` in your validator submission call.",
            )
        else:
            add_check(
                "WeightsVersionKey",
                True,
                "OK",
                f"Submitted `version_key={version_key}` >= required `{hyperparams.weights_version}`.",
            )

    # 5. Weight vector length & max-weight checks
    if weight_count is not None and action != "serve_axon":
        if weight_count < hyperparams.min_allowed_weights:
            add_check(
                "MinAllowedWeights",
                False,
                "CRITICAL",
                f"Weight vector has {weight_count} UID(s), below `min_allowed_weights={hyperparams.min_allowed_weights}` (reverts with `WeightVecLengthIsLow`).",
                f"Score at least {hyperparams.min_allowed_weights} distinct valid UIDs before submitting.",
            )
        elif neurons and weight_count > len(neurons):
            add_check(
                "MaxUidBounds",
                False,
                "CRITICAL",
                f"Weight vector targets {weight_count} UIDs, exceeding subnet neuron count ({len(neurons)}).",
                "Resync metagraph and prune stale/deregistered UIDs.",
            )
        else:
            add_check(
                "MinAllowedWeights",
                True,
                "OK",
                f"Weight count ({weight_count}) satisfies min_allowed_weights={hyperparams.min_allowed_weights}.",
            )

    if max_weight_u16 is not None and action != "serve_axon":
        if max_weight_u16 > hyperparams.max_weights_limit:
            add_check(
                "MaxWeightsLimit",
                False,
                "CRITICAL",
                f"Single weight {max_weight_u16} exceeds `max_weights_limit={hyperparams.max_weights_limit}` (reverts with `MaxWeightExceeded`).",
                f"Cap individual u16 weights at <= {hyperparams.max_weights_limit} via `process_weights_for_netuid`.",
            )
        else:
            add_check(
                "MaxWeightsLimit",
                True,
                "OK",
                f"Max u16 weight ({max_weight_u16}) <= max_weights_limit ({hyperparams.max_weights_limit}).",
            )

    # 6. Validator / Hotkey on-chain state checks
    target_neuron: NeuronMetrics | None = None
    if uid is not None:
        target_neuron = next((n for n in neurons if n.uid == uid), None)
    elif hotkey:
        target_neuron = next((n for n in neurons if n.hotkey == hotkey), None)

    stake_unit = "TAO" if netuid == 0 else "α"
    if uid is not None or hotkey:
        if target_neuron is None:
            add_check(
                "HotkeyRegistered",
                False,
                "CRITICAL",
                f"Target neuron (uid={uid}, hotkey={hotkey}) not found in subnet {netuid} metagraph (reverts with `HotKeyNotRegisteredInSubNet`).",
                f"Register hotkey on subnet {netuid} via `btcli subnet register --netuid {netuid}`.",
            )
        else:
            add_check(
                "HotkeyRegistered",
                True,
                "OK",
                f"Found UID {target_neuron.uid} ({target_neuron.hotkey[:10]}..., stake={target_neuron.stake_tao:.2f} {stake_unit}).",
            )
            if action not in ("serve_axon", "serve_axon_tls"):
                if not target_neuron.validator_permit:
                    add_check(
                        "ValidatorPermit",
                        False,
                        "CRITICAL",
                        f"UID {target_neuron.uid} does NOT have `validator_permit=True` (reverts with `NeuronNoValidatorPermit`; stake={target_neuron.stake_tao:.2f} {stake_unit}; max_validators={hyperparams.max_validators}).",
                        "Increase stake on this hotkey to enter the top validator permit set before submitting weights.",
                    )
                else:
                    add_check(
                        "ValidatorPermit",
                        True,
                        "OK",
                        f"UID {target_neuron.uid} holds active validator_permit with {target_neuron.stake_tao:.2f} {stake_unit} stake.",
                    )

                # Rate-limit exact block calculation
                elapsed = max(0, block_number - target_neuron.last_update)
                if target_neuron.last_update > 0 and elapsed < hyperparams.weights_rate_limit:
                    blocks_to_wait = hyperparams.weights_rate_limit - elapsed
                    next_allowed_block = target_neuron.last_update + hyperparams.weights_rate_limit
                    add_check(
                        "WeightsRateLimit",
                        False,
                        "CRITICAL",
                        f"Only {elapsed} blocks elapsed since UID {target_neuron.uid}'s last update at block {target_neuron.last_update}; rate limit is {hyperparams.weights_rate_limit} blocks (~{blocks_to_wait * 12}s remaining).",
                        f"Wait {blocks_to_wait} blocks until block #{next_allowed_block} before calling `{action}`.",
                    )
                else:
                    add_check(
                        "WeightsRateLimit",
                        True,
                        "OK",
                        f"Elapsed {elapsed} blocks since last_update={target_neuron.last_update} >= weights_rate_limit={hyperparams.weights_rate_limit}.",
                    )
            else:
                add_check(
                    "ServingRateLimit",
                    True,
                    "OK",
                    f"Subnet {netuid} `serving_rate_limit` is {hyperparams.serving_rate_limit} block(s); current axon={target_neuron.axon_ip}:{target_neuron.axon_port}.",
                )

    has_critical_fail = any((not c["passed"]) and c["severity"] in ("CRITICAL", "HIGH") for c in checks)
    has_any_fail = any(not c["passed"] for c in checks)
    status = "WILL_FAIL" if has_critical_fail else ("WARNING" if has_any_fail else "PASS")

    if action in ("serve_axon", "serve_axon_tls"):
        suggested_cli = f"subtensor.serve_axon(netuid={netuid}, axon=axon)"
    else:
        rec_method = "commit_weights" if hyperparams.commit_reveal_weights_enabled else "set_weights"
        suggested_cli = (
            f"subtensor.{rec_method}(wallet=wallet, netuid={netuid}, "
            f"uids=uids, weights=weights, version_key={hyperparams.weights_version})"
        )

    return WeightTxDiagnosis(
        netuid=netuid,
        action=action,
        status=status,
        block_number=block_number,
        checks=checks,
        root_causes=root_causes,
        remediations=remediations,
        next_allowed_block=next_allowed_block,
        blocks_to_wait=blocks_to_wait,
        suggested_cli=suggested_cli,
    )
