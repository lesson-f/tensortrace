"""Consensus, Economic Decentralization & Weight-Anomaly Security Engine.

Computes quantitative diagnostics for any Bittensor subnet:
1. Stake Concentration & Decentralization: Nakamoto Coefficient (33% & 51%), HHI, Gini, Top-3 Share
2. Validator Liveness & Stale-Weight Risk: `current_block - last_update` vs `tempo` & `weights_rate_limit`
3. Weight-Copying & Collusion Cluster Detection: Pairwise Cosine Similarity & Jaccard Overlap on live validator weight vectors
4. Incentive-vs-Emission & Trust-vs-Consensus Divergence: Bond-clipping victims, ghost validators, and outlier miners
5. Subnet Governance & Commit-Reveal / Liquid-Alpha Posture Audit
6. Composite Health Score (0-100) + Letter Risk Grade
"""

from __future__ import annotations

import math
from statistics import median
from typing import Any

from .models import (
    ChainHead,
    DiagnosticFinding,
    DynamicSubnet,
    NeuronMetrics,
    SubnetHyperparams,
    SubnetReport,
    WeightCopyPair,
)


def compute_nakamoto_coefficient(stakes: list[float], threshold: float = 0.51) -> int:
    """Minimum number of top entities controlling >= threshold fraction of total stake."""
    positive = sorted((s for s in stakes if s > 0), reverse=True)
    total = sum(positive)
    if total <= 0:
        return 0
    acc = 0.0
    for idx, val in enumerate(positive, start=1):
        acc += val
        if acc / total >= threshold:
            return idx
    return len(positive)


def compute_hhi(stakes: list[float]) -> float:
    """Herfindahl-Hirschman Index normalized to [0.0, 1.0] (1.0 = single monopoly)."""
    positive = [s for s in stakes if s > 0]
    total = sum(positive)
    if total <= 0:
        return 0.0
    return sum((s / total) ** 2 for s in positive)


def compute_gini(values: list[float]) -> float:
    """Gini inequality coefficient in [0.0, 1.0]."""
    vals = sorted(max(0.0, v) for v in values)
    n = len(vals)
    total = sum(vals)
    if n <= 1 or total <= 0:
        return 0.0
    weighted_sum = sum((i + 1) * v for i, v in enumerate(vals))
    return (2.0 * weighted_sum) / (n * total) - (n + 1.0) / n


def cosine_similarity_sparse(
    vec_a: list[tuple[int, int]],
    vec_b: list[tuple[int, int]],
) -> tuple[float, float, int]:
    """Return (cosine_similarity, jaccard_overlap, shared_non_zero_targets) for two sparse weight vectors."""
    map_a = {uid: float(w) for uid, w in vec_a if w > 0}
    map_b = {uid: float(w) for uid, w in vec_b if w > 0}
    if not map_a or not map_b:
        return 0.0, 0.0, 0

    keys_a = set(map_a)
    keys_b = set(map_b)
    shared = keys_a & keys_b
    union = keys_a | keys_b
    jaccard = len(shared) / len(union) if union else 0.0
    if not shared:
        return 0.0, 0.0, 0

    dot = sum(map_a[k] * map_b[k] for k in shared)
    norm_a = math.sqrt(sum(v * v for v in map_a.values()))
    norm_b = math.sqrt(sum(v * v for v in map_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0, jaccard, len(shared)
    cos = min(1.0, max(0.0, dot / (norm_a * norm_b)))
    return cos, jaccard, len(shared)


def identify_burn_uids(
    neurons: list[NeuronMetrics],
    subnet: DynamicSubnet | None = None,
) -> tuple[set[int], float]:
    """Identify dTAO emission-burn / owner-sink UIDs so burn consensus is not misclassified as weight copying.

    On Dynamic TAO (Subtensor v602), many subnets burn 40%-95%+ of miner emissions by instructing
    validators to assign dominant weight to the subnet owner's UID, UID 0, or an unserved sink neuron
    (`axon_port == 0`). Including that constant burn weight in raw L2 cosine similarity artificially
    inflates pairwise similarity toward 1.0 even when validators score real miners differently.
    """
    if subnet is not None and subnet.netuid == 0:
        return set(), 0.0

    by_uid = {n.uid: n for n in neurons}
    active_vals = [
        n
        for n in neurons
        if n.validator_permit and sum(w for _, w in n.weights if w > 0) > 0
    ]
    if not active_vals:
        return set(), 0.0

    per_val_shares: list[dict[int, float]] = []
    target_uids: set[int] = set()
    for v in active_vals:
        tot = float(sum(w for _, w in v.weights if w > 0))
        if tot <= 0:
            continue
        shares = {u: w / tot for u, w in v.weights if w > 0}
        per_val_shares.append(shares)
        target_uids.update(shares.keys())

    if not per_val_shares:
        return set(), 0.0

    owner_hk = subnet.owner_hotkey if subnet else ""
    owner_ck = subnet.owner_coldkey if subnet else ""

    burn_uids: set[int] = set()
    total_burn_share = 0.0
    min_voters = 2 if len(per_val_shares) >= 2 else 1

    for uid in sorted(target_uids):
        voter_shares = [s.get(uid, 0.0) for s in per_val_shares]
        nonzero_voters = sum(1 for x in voter_shares if x > 0.0)
        if nonzero_voters < min_voters:
            continue
        med_share = float(median(voter_shares))
        target_n = by_uid.get(uid)
        unserved = (target_n is None) or (target_n.axon_port == 0)
        is_owner = bool(
            target_n
            and owner_hk
            and (target_n.hotkey == owner_hk or target_n.coldkey == owner_ck)
        )

        if is_owner and (unserved or med_share >= 0.40) and med_share >= 0.25:
            burn_uids.add(uid)
            total_burn_share += med_share
        elif uid == 0 and unserved and med_share >= 0.35:
            burn_uids.add(uid)
            total_burn_share += med_share
        elif unserved and med_share >= 0.50:
            burn_uids.add(uid)
            total_burn_share += med_share

    return burn_uids, min(1.0, total_burn_share)


def detect_weight_copying(
    neurons: list[NeuronMetrics],
    cosine_threshold: float = 0.96,
    min_targets: int = 3,
    max_pairs: int = 25,
    burn_uids: set[int] | None = None,
    min_jaccard: float = 0.50,
    current_block: int | None = None,
    max_lag_blocks: int | None = None,
) -> list[WeightCopyPair]:
    """Detect suspiciously identical validator weight vectors after stripping dTAO burn-sink UIDs."""
    excluded_burn = burn_uids or set()
    candidates: list[NeuronMetrics] = []
    for n in neurons:
        if not n.validator_permit:
            continue
        if current_block is not None and max_lag_blocks is not None:
            if n.last_update == 0 or (current_block - n.last_update) > max_lag_blocks:
                continue
        non_burn_nz = sum(1 for u, w in n.weights if w > 0 and u not in excluded_burn)
        if non_burn_nz >= min_targets:
            candidates.append(n)

    pairs: list[WeightCopyPair] = []
    for i in range(len(candidates)):
        a = candidates[i]
        vec_a_clean = [(u, w) for u, w in a.weights if w > 0 and u not in excluded_burn]
        map_a_clean = dict(vec_a_clean)
        for j in range(i + 1, len(candidates)):
            b = candidates[j]
            vec_b_clean = [(u, w) for u, w in b.weights if w > 0 and u not in excluded_burn]
            cos, jaccard, shared = cosine_similarity_sparse(vec_a_clean, vec_b_clean)
            if cos >= cosine_threshold and jaccard >= min_jaccard and shared >= min_targets:
                raw_cos, _, _ = cosine_similarity_sparse(a.weights, b.weights)
                exact = map_a_clean == dict(vec_b_clean)
                pairs.append(
                    WeightCopyPair(
                        uid_a=a.uid,
                        uid_b=b.uid,
                        hotkey_a=a.hotkey,
                        hotkey_b=b.hotkey,
                        cosine_similarity=round(cos, 5),
                        jaccard_overlap=round(jaccard, 4),
                        shared_targets=shared,
                        stake_a_tao=round(a.stake_tao, 2),
                        stake_b_tao=round(b.stake_tao, 2),
                        raw_cosine_similarity=round(raw_cos, 5),
                        exact_match=exact,
                    )
                )
    pairs.sort(
        key=lambda p: (
            not p.exact_match,
            -p.cosine_similarity,
            -(p.stake_a_tao + p.stake_b_tao),
        )
    )
    return pairs[:max_pairs]


def analyze_subnet(
    head: ChainHead,
    subnet: DynamicSubnet | None,
    hyperparams: SubnetHyperparams | None,
    neurons: list[NeuronMetrics],
) -> SubnetReport:
    """Run full consensus, decentralization, liveness, and security diagnostics on a subnet."""
    current_block = head.block_number
    tempo = (
        hyperparams.tempo
        if hyperparams and hyperparams.tempo > 0
        else (subnet.tempo if subnet and subnet.tempo > 0 else 360)
    )
    rate_limit = hyperparams.weights_rate_limit if hyperparams else 100
    stale_threshold = max(tempo * 2, rate_limit * 2, 200)

    active_neurons = [n for n in neurons if n.active]
    validators = [n for n in neurons if n.validator_permit]
    miners = [n for n in neurons if not n.validator_permit]

    netuid = subnet.netuid if subnet else (hyperparams.netuid if hyperparams else 1)
    stake_unit = "τ" if netuid == 0 else "α"
    spot_price = subnet.spot_price_tao if subnet else 0.0

    val_stakes = [v.stake_tao for v in validators]
    all_stakes = [n.stake_tao for n in neurons]
    total_stake_tao = sum(all_stakes)
    total_stake_tao_equiv = (
        total_stake_tao if netuid == 0 else (total_stake_tao * spot_price)
    )
    stake_basis = val_stakes if sum(val_stakes) > 0 else all_stakes

    nakamoto_33 = compute_nakamoto_coefficient(stake_basis, 0.3334)
    nakamoto_51 = compute_nakamoto_coefficient(stake_basis, 0.51)
    stake_hhi = compute_hhi(stake_basis)
    stake_gini = compute_gini(stake_basis)

    sorted_basis = sorted(stake_basis, reverse=True)
    basis_sum = sum(sorted_basis)
    top3_share = (sum(sorted_basis[:3]) / basis_sum) if basis_sum > 0 else 0.0

    # Validator liveness analysis
    val_lags: list[int] = []
    stale_validators: list[NeuronMetrics] = []
    ghost_validators: list[NeuronMetrics] = []
    validator_rows: list[dict[str, Any]] = []

    for v in sorted(validators, key=lambda x: -x.stake_rao):
        lag = max(0, current_block - v.last_update) if v.last_update > 0 else current_block
        val_lags.append(lag)
        is_stale = lag > stale_threshold or v.last_update == 0
        if is_stale:
            stale_validators.append(v)
        if v.stake_tao > 100.0 and v.dividends == 0.0 and v.validator_trust == 0.0:
            ghost_validators.append(v)

        status = "HEALTHY"
        if v.last_update == 0:
            status = "NEVER_SET"
        elif lag > stale_threshold * 2:
            status = "CRITICAL_STALE"
        elif is_stale:
            status = "STALE"
        elif v.validator_trust < 0.05 and v.dividends < 0.01 and v.stake_tao > 1000:
            status = "LOW_VTRUST"

        validator_rows.append(
            {
                "uid": v.uid,
                "hotkey": v.hotkey,
                "coldkey": v.coldkey,
                "stake_tao": round(v.stake_tao, 2),
                "stake_share": round((v.stake_tao / basis_sum) if basis_sum > 0 else 0.0, 4),
                "dividends": round(v.dividends, 5),
                "validator_trust": round(v.validator_trust, 5),
                "emission_tao": round(v.emission_tao, 6),
                "last_update": v.last_update,
                "lag_blocks": lag,
                "weight_targets": sum(1 for _, w in v.weights if w > 0),
                "bond_targets": sum(1 for _, b in v.bonds if b > 0),
                "status": status,
            }
        )

    median_lag = int(median(val_lags)) if val_lags else 0
    max_lag = max(val_lags) if val_lags else 0

    # dTAO Burn-Sink Identification & Burn-Debiased Weight-Copying Detection
    burn_uids, burn_share = identify_burn_uids(neurons, subnet=subnet)
    weight_vectors_visible = sum(
        1 for v in validators if sum(1 for _, w in v.weights if w > 0) > 0
    )
    # Subtensor Yuma Consensus marks validators inactive once `current_block - last_update > activity_cutoff`
    activity_cutoff = (
        hyperparams.activity_cutoff
        if (hyperparams and hyperparams.activity_cutoff > 0)
        else max(stale_threshold * 10, 5000)
    )
    weight_copy_pairs = detect_weight_copying(
        neurons,
        burn_uids=burn_uids,
        min_jaccard=0.50,
        current_block=current_block,
        max_lag_blocks=activity_cutoff,
    )

    # Pre-clipping stake-weighted validator score: sum_i (s_i * w_{i,j} / sum_k w_{i,k})
    live_scoring_vals = [
        v
        for v in validators
        if v.stake_tao > 0
        and v.last_update > 0
        and (current_block - v.last_update) <= activity_cutoff
        and sum(w for _, w in v.weights if w > 0) > 0
    ]
    scoring_stake_sum = sum(v.stake_tao for v in live_scoring_vals)
    unclipped_scores: dict[int, float] = {}
    if scoring_stake_sum > 0:
        for v in live_scoring_vals:
            v_share = v.stake_tao / scoring_stake_sum
            w_tot = float(sum(w for _, w in v.weights if w > 0))
            for target_uid, w_val in v.weights:
                if w_val > 0:
                    unclipped_scores[target_uid] = (
                        unclipped_scores.get(target_uid, 0.0) + v_share * (w_val / w_tot)
                    )

    # Yuma Clipping, Trust-vs-Consensus (legacy v1) & Incentive-vs-Emission Divergence
    # Note: In Subtensor v602 (Yuma v2+), NeuronInfo.trust is deprecated/zeroed on-chain for all neurons,
    # so comparing trust==0 against consensus would falsely flag top miners/burn sinks.
    has_legacy_miner_trust = any(n.trust > 0.0 for n in neurons)
    pure_miner_neurons = [n for n in neurons if n.dividends == 0.0]
    total_pure_miner_inc = sum(n.incentive for n in pure_miner_neurons)
    total_pure_miner_em = sum(n.emission_tao for n in pure_miner_neurons)

    divergence_outliers: list[dict[str, Any]] = []
    for n in neurons:
        raw_score = unclipped_scores.get(n.uid, n.consensus)
        tc_gap = abs(n.trust - n.consensus) if has_legacy_miner_trust else abs(raw_score - n.incentive)
        ie_gap = 0.0
        if n.dividends == 0.0 and total_pure_miner_inc > 0.01 and total_pure_miner_em > 0:
            inc_share = n.incentive / total_pure_miner_inc
            em_share = n.emission_tao / total_pure_miner_em
            # Guard against u16 quantization dust (e.g. 3/65535 = 0.00005) when 95%+ is burned
            if n.incentive >= 0.005 or em_share >= 0.02:
                ie_gap = abs(inc_share - em_share)

        reason = None
        if has_legacy_miner_trust and tc_gap >= 0.25 and (n.trust > 0.05 or n.consensus > 0.05):
            reason = f"Trust ({n.trust:.3f}) vs Consensus ({n.consensus:.3f}) gap = {tc_gap:.3f} (Yuma weight-clipping signal)"
        elif (
            (not has_legacy_miner_trust)
            and (not n.validator_permit)
            and (n.uid not in burn_uids)
            and scoring_stake_sum > 0
            and tc_gap >= 0.08
            and max(raw_score, n.incentive) >= 0.05
        ):
            reason = (
                f"Pre-clip stake-weighted score ({raw_score:.3f}) vs clipped Incentive ({n.incentive:.3f}) "
                f"gap = {tc_gap:.3f} (Yuma kappa-clipping active)"
            )
        elif n.dividends == 0.0 and ie_gap >= 0.04:
            inc_s = (n.incentive / total_pure_miner_inc) * 100.0
            em_s = (n.emission_tao / total_pure_miner_em) * 100.0
            reason = f"Incentive share ({inc_s:.2f}%) diverges from miner Emission share ({em_s:.2f}%)"
        elif n.active and not n.validator_permit and n.incentive > 0.005 and n.emission_rao == 0:
            reason = f"Non-zero incentive ({n.incentive:.4f}) but zero emission (possible subnet emission pause or bond lag)"

        if reason:
            divergence_outliers.append(
                {
                    "uid": n.uid,
                    "hotkey": n.hotkey,
                    "role": "burn_sink" if n.uid in burn_uids else ("validator" if n.validator_permit else "miner"),
                    "trust": round(n.trust, 4),
                    "unclipped_score": round(raw_score, 4),
                    "consensus": round(n.consensus, 4),
                    "incentive": round(n.incentive, 4),
                    "emission_tao": round(n.emission_tao, 6),
                    "tc_gap": round(tc_gap, 4),
                    "ie_gap": round(ie_gap, 4),
                    "reason": reason,
                }
            )
    divergence_outliers.sort(key=lambda x: -(x["tc_gap"] + x["ie_gap"]))
    divergence_outliers = divergence_outliers[:20]

    # Top miners snapshot for UI & CLI (includes high-stake miners with accidental validator_permit when dividends==0)
    miner_candidates = [
        m for m in neurons if (not m.validator_permit) or (m.incentive > 0.0 and m.dividends == 0.0)
    ]
    top_miners = [
        {
            "uid": m.uid,
            "hotkey": m.hotkey,
            "active": m.active,
            "is_burn_sink": m.uid in burn_uids,
            "incentive": round(m.incentive, 5),
            "consensus": round(m.consensus, 5),
            "trust": round(m.trust, 5),
            "unclipped_score": round(unclipped_scores.get(m.uid, m.consensus), 5),
            "emission_tao": round(m.emission_tao, 6),
            "stake_tao": round(m.stake_tao, 2),
            "axon": (
                "burn-sink"
                if (m.uid in burn_uids and not m.axon_port)
                else (f"{m.axon_ip}:{m.axon_port}" if m.axon_port else "unserved")
            ),
            "pruning_score": m.pruning_score,
        }
        for m in sorted(miner_candidates, key=lambda x: (-x.incentive, -x.emission_rao))[:30]
    ]

    # Generate actionable findings & compute Health Score (0..100)
    findings: list[DiagnosticFinding] = []
    penalty = 0

    # 1. Concentration findings
    if len(validators) == 1:
        penalty += 38
        findings.append(
            DiagnosticFinding(
                code="CONC_SINGLE_VALIDATOR_SPOF",
                severity="CRITICAL",
                category="CONCENTRATION",
                title="Single-Validator Consensus Monopoly (SPOF)",
                summary=f"Only 1 permitted validator (UID {validator_rows[0]['uid']}) controls 100% of weight setting (HHI = 1.000). Consensus halts if this single key goes offline.",
                metric_value="1 validator, HHI = 1.000",
                remediation="Onboard independent validators and distribute stake so no single hotkey acts as a single point of failure.",
                affected_uids=[validator_rows[0]["uid"]],
            )
        )
    elif validators and nakamoto_51 <= 2:
        penalty += 25
        findings.append(
            DiagnosticFinding(
                code="CONC_CRITICAL_NAKAMOTO",
                severity="CRITICAL",
                category="CONCENTRATION",
                title="Severe Validator Stake Centralization",
                summary=f"Only {nakamoto_51} validator(s) control >=51% of subnet validator stake (Top-3 share: {top3_share*100:.1f}%, HHI: {stake_hhi:.3f}).",
                metric_value=f"Nakamoto-51 = {nakamoto_51}, HHI = {stake_hhi:.3f}",
                remediation="Recruit independent high-stake validators or incentivize delegated stake diversity to mitigate 51% Yuma consensus capture.",
                affected_uids=[v["uid"] for v in validator_rows[:nakamoto_51]],
            )
        )
    elif validators and (nakamoto_51 <= 4 or stake_hhi >= 0.25):
        penalty += 12
        findings.append(
            DiagnosticFinding(
                code="CONC_MODERATE_HHI",
                severity="MEDIUM",
                category="CONCENTRATION",
                title="Elevated Stake Concentration",
                summary=f"Nakamoto-51 is {nakamoto_51} with HHI={stake_hhi:.3f} (Top-3 validators hold {top3_share*100:.1f}% of stake).",
                metric_value=f"Nakamoto-51 = {nakamoto_51}, Top-3 = {top3_share*100:.1f}%",
                remediation="Monitor top-3 validator voting alignment and encourage stake delegation across the long tail of validators.",
                affected_uids=[v["uid"] for v in validator_rows[:3]],
            )
        )

    # 2. Validator liveness findings
    if validators:
        stale_ratio = len(stale_validators) / len(validators)
        if stale_ratio >= 0.35:
            penalty += 22
            findings.append(
                DiagnosticFinding(
                    code="LIVE_HIGH_STALE_VALIDATORS",
                    severity="HIGH",
                    category="LIVENESS",
                    title="High Fraction of Stale Validators",
                    summary=f"{len(stale_validators)}/{len(validators)} ({stale_ratio*100:.0f}%) permitted validators have not updated weights within {stale_threshold} blocks (max lag: {max_lag} blocks).",
                    metric_value=f"{len(stale_validators)}/{len(validators)} stale (median lag {median_lag} blk)",
                    remediation="Run `tensortrace debug-tx` on stale validator UIDs to diagnose Commit-Reveal mismatch, WeightsRateLimit, or version_key drift.",
                    affected_uids=[v.uid for v in stale_validators[:10]],
                )
            )
        elif stale_validators:
            penalty += 8
            findings.append(
                DiagnosticFinding(
                    code="LIVE_SOME_STALE_VALIDATORS",
                    severity="MEDIUM",
                    category="LIVENESS",
                    title="Stale Validator Weight Updates Detected",
                    summary=f"{len(stale_validators)} validator(s) lag behind the {stale_threshold}-block freshness threshold (median lag: {median_lag} blocks).",
                    metric_value=f"{len(stale_validators)} stale validator(s)",
                    remediation="Check validator axon/RPC health and confirm `weights_version` matches subnet hyperparameter.",
                    affected_uids=[v.uid for v in stale_validators[:10]],
                )
            )

    if ghost_validators:
        penalty += 6
        findings.append(
            DiagnosticFinding(
                code="LIVE_GHOST_VALIDATORS",
                severity="LOW",
                category="LIVENESS",
                title="Staked Validators Earning Zero Dividends",
                summary=f"{len(ghost_validators)} validator(s) hold >100 {stake_unit} stake but currently earn 0 dividends and 0 validator trust.",
                metric_value=f"{len(ghost_validators)} ghost validator(s)",
                remediation="Verify whether these validators are setting weights out of consensus or failing commit-reveal reveals.",
                affected_uids=[v.uid for v in ghost_validators[:10]],
            )
        )

    # 3. dTAO Emission Burn Sink transparency (informational, 0 penalty — intentional subnet tokenomics)
    if burn_uids and burn_share >= 0.25:
        burn_list = sorted(burn_uids)
        findings.append(
            DiagnosticFinding(
                code="ECON_EMISSION_BURN_ACTIVE",
                severity="INFO",
                category="EMISSION_DRIFT",
                title="dTAO Owner / Sink Emission Burn Active",
                summary=(
                    f"Validators direct ~{burn_share*100:.1f}% of miner weight to burn-sink UID(s) {burn_list}. "
                    f"TensorTrace automatically strips burn UIDs before computing weight-copying similarity."
                ),
                metric_value=f"{burn_share*100:.1f}% burned -> UID {burn_list[0]}",
                remediation="No action required if intentional burn policy; weight-copying metrics below reflect de-burned miner evaluations only.",
                affected_uids=burn_list,
            )
        )

    # 4. Weight-copying findings (de-burned miner-only similarity)
    if weight_copy_pairs:
        exact_pairs = [p for p in weight_copy_pairs if p.exact_match]
        sev = (
            "HIGH"
            if exact_pairs or len(weight_copy_pairs) >= 3 or weight_copy_pairs[0].cosine_similarity >= 0.995
            else "MEDIUM"
        )
        penalty += 18 if sev == "HIGH" else 10
        affected = sorted({uid for p in weight_copy_pairs for uid in (p.uid_a, p.uid_b)})
        top_p = weight_copy_pairs[0]
        deburn_note = (
            f" after stripping burn UID(s) {sorted(burn_uids)}" if burn_uids else ""
        )
        clone_note = (
            f" ({len(exact_pairs)} bit-for-bit identical u16 vector clone pair(s))"
            if exact_pairs
            else ""
        )
        cr_enabled = bool(hyperparams and hyperparams.commit_reveal_weights_enabled)
        if cr_enabled:
            copy_fix = (
                "CRv3 is already enabled: bit-for-bit identical vectors indicate centralized off-chain scoring APIs, "
                "multi-hotkey operator mirroring, or prior-epoch replay. Diversify independent validator evaluators, "
                "increase `commit_reveal_period` (>1 tempo), and enable `liquid_alpha_enabled`."
            )
        else:
            copy_fix = (
                "Enable Commit-Reveal (`commit_reveal_weights_enabled=True` / CRv3 timelocked weights) "
                "and `liquid_alpha_enabled=True` to block free-riding on-chain weight copiers."
            )
        findings.append(
            DiagnosticFinding(
                code="COPY_WEIGHT_MIRRORING",
                severity=sev,
                category="WEIGHT_COPYING",
                title="Validator Weight-Copying / Identical Scoring Cluster",
                summary=(
                    f"Detected {len(weight_copy_pairs)} active validator pair(s) with non-burn miner cosine >=0.96 & Jaccard >=0.50"
                    f"{deburn_note}{clone_note} "
                    f"(top: UID {top_p.uid_a} <-> UID {top_p.uid_b} at cos={top_p.cosine_similarity:.4f}, "
                    f"Jaccard={top_p.jaccard_overlap:.2f} over {top_p.shared_targets} non-burn targets)."
                ),
                metric_value=(
                    f"{len(weight_copy_pairs)} pair(s) ({len(exact_pairs)} exact), max cos = {top_p.cosine_similarity:.4f}"
                ),
                remediation=copy_fix,
                affected_uids=affected[:12],
            )
        )

    # 4. Divergence findings
    if len(divergence_outliers) >= 5:
        penalty += 10
        findings.append(
            DiagnosticFinding(
                code="DRIFT_TRUST_CONSENSUS_GAP",
                severity="MEDIUM",
                category="EMISSION_DRIFT",
                title="Trust-vs-Consensus / Emission Divergence Outliers",
                summary=f"Found {len(divergence_outliers)} neuron(s) with significant Trust-vs-Consensus or Incentive-vs-Emission gaps, indicating validator disagreement or Yuma clipping.",
                metric_value=f"{len(divergence_outliers)} outlier neuron(s)",
                remediation="Audit validator scoring determinism and inspect clipped weights across epochs to ensure honest miners are not penalized by noisy evaluators.",
                affected_uids=[d["uid"] for d in divergence_outliers[:10]],
            )
        )

    # 5. Hyperparameter & security posture findings
    if hyperparams:
        if not hyperparams.commit_reveal_weights_enabled:
            penalty += 10
            findings.append(
                DiagnosticFinding(
                    code="CFG_COMMIT_REVEAL_OFF",
                    severity="MEDIUM",
                    category="CONFIG",
                    title="Commit-Reveal Weights Disabled",
                    summary="Public on-chain `set_weights` allows competing validators to copy weight vectors before epoch settlement.",
                    metric_value="commit_reveal_weights_enabled = False",
                    remediation="Enable Commit-Reveal (CRv3 / timelocked weights) via subnet owner admin call to eliminate free-riding weight copiers.",
                )
            )
        if hyperparams.weights_rate_limit > hyperparams.tempo and hyperparams.tempo > 0:
            penalty += 8
            findings.append(
                DiagnosticFinding(
                    code="CFG_RATE_LIMIT_EXCEEDS_TEMPO",
                    severity="MEDIUM",
                    category="CONFIG",
                    title="Weights Rate Limit Exceeds Subnet Tempo",
                    summary=f"`weights_rate_limit` ({hyperparams.weights_rate_limit} blocks) exceeds `tempo` ({hyperparams.tempo} blocks), preventing validators from updating every epoch.",
                    metric_value=f"rate_limit={hyperparams.weights_rate_limit} > tempo={hyperparams.tempo}",
                    remediation="Align `weights_rate_limit <= tempo` or account for multi-epoch submission cadence in validator bots.",
                )
            )
        if hyperparams.subnet_is_active is False:
            penalty += 15
            findings.append(
                DiagnosticFinding(
                    code="CFG_SUBNET_INACTIVE",
                    severity="HIGH",
                    category="CONFIG",
                    title="Subnet Emissions Inactive",
                    summary="`subnet_is_active` is False — epoch emissions are paused until the subnet start call is triggered.",
                    metric_value="subnet_is_active = False",
                    remediation="Invoke subnet start call once initial miners/validators are ready.",
                )
            )

    if not findings:
        findings.append(
            DiagnosticFinding(
                code="HEALTH_ALL_CLEAR",
                severity="INFO",
                category="CONFIG",
                title="No Critical Consensus Anomalies Detected",
                summary="Validator stake distribution, weight update liveness, and hyperparameter posture are within healthy bounds.",
                metric_value="0 alerts",
                remediation="Continue monitoring validator lag and cosine weight similarity across epochs.",
            )
        )

    health_score = max(0, min(100, 100 - penalty))
    if health_score >= 85:
        risk_grade = "A"
    elif health_score >= 70:
        risk_grade = "B"
    elif health_score >= 55:
        risk_grade = "C"
    elif health_score >= 40:
        risk_grade = "D"
    else:
        risk_grade = "F"

    return SubnetReport(
        head=head,
        subnet=subnet,
        hyperparams=hyperparams,
        health_score=health_score,
        risk_grade=risk_grade,
        total_neurons=len(neurons),
        active_neurons=len(active_neurons),
        validator_count=len(validators),
        miner_count=len(miners),
        total_stake_tao=total_stake_tao,
        nakamoto_33=nakamoto_33,
        nakamoto_51=nakamoto_51,
        stake_hhi=stake_hhi,
        stake_gini=stake_gini,
        top3_stake_share=top3_share,
        stale_validator_count=len(stale_validators),
        median_validator_lag_blocks=median_lag,
        max_validator_lag_blocks=max_lag,
        weight_vectors_visible=weight_vectors_visible,
        weight_copy_pairs=weight_copy_pairs,
        divergence_outliers=divergence_outliers,
        findings=findings,
        validators=validator_rows,
        top_miners=top_miners,
        stake_unit=stake_unit,
        total_stake_tao_equiv=total_stake_tao_equiv,
        burn_uids=sorted(burn_uids),
        burn_weight_share=burn_share,
    )
