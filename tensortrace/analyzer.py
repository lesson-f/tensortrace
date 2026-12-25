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


def detect_weight_copying(
    neurons: list[NeuronMetrics],
    cosine_threshold: float = 0.96,
    min_targets: int = 3,
    max_pairs: int = 25,
) -> list[WeightCopyPair]:
    """Detect suspiciously identical validator weight vectors (weight-copying / cartel mirroring)."""
    candidates = [
        n
        for n in neurons
        if n.validator_permit and sum(1 for _, w in n.weights if w > 0) >= min_targets
    ]
    pairs: list[WeightCopyPair] = []
    for i in range(len(candidates)):
        a = candidates[i]
        for j in range(i + 1, len(candidates)):
            b = candidates[j]
            cos, jaccard, shared = cosine_similarity_sparse(a.weights, b.weights)
            if cos >= cosine_threshold and shared >= min_targets:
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
                    )
                )
    pairs.sort(key=lambda p: (-p.cosine_similarity, -(p.stake_a_tao + p.stake_b_tao)))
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

    val_stakes = [v.stake_tao for v in validators]
    all_stakes = [n.stake_tao for n in neurons]
    total_stake_tao = sum(all_stakes)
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
        elif v.validator_trust < 0.05 and v.stake_tao > 1000:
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

    # Weight-copying detection
    weight_vectors_visible = sum(
        1 for v in validators if sum(1 for _, w in v.weights if w > 0) > 0
    )
    weight_copy_pairs = detect_weight_copying(neurons)

    # Incentive-vs-Emission & Trust-vs-Consensus divergence
    total_miner_incentive = sum(m.incentive for m in miners)
    total_miner_emission = sum(m.emission_tao for m in miners)
    divergence_outliers: list[dict[str, Any]] = []
    for n in neurons:
        # 1. Trust vs Consensus divergence (Yuma clipping / erratic validator scoring)
        tc_gap = abs(n.trust - n.consensus)
        inc_share = (n.incentive / total_miner_incentive) if total_miner_incentive > 0 else 0.0
        em_share = (n.emission_tao / total_miner_emission) if total_miner_emission > 0 else 0.0
        ie_gap = abs(inc_share - em_share) if not n.validator_permit else 0.0

        reason = None
        if tc_gap >= 0.25 and (n.trust > 0.05 or n.consensus > 0.05):
            reason = f"Trust ({n.trust:.3f}) vs Consensus ({n.consensus:.3f}) gap = {tc_gap:.3f} (Yuma weight-clipping signal)"
        elif not n.validator_permit and ie_gap >= 0.04 and total_miner_emission > 0:
            reason = f"Incentive share ({inc_share*100:.2f}%) diverges from Emission share ({em_share*100:.2f}%)"
        elif n.active and not n.validator_permit and n.incentive > 0.005 and n.emission_rao == 0:
            reason = f"Non-zero incentive ({n.incentive:.4f}) but zero emission (possible subnet emission pause or bond lag)"

        if reason:
            divergence_outliers.append(
                {
                    "uid": n.uid,
                    "hotkey": n.hotkey,
                    "role": "validator" if n.validator_permit else "miner",
                    "trust": round(n.trust, 4),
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

    # Top miners snapshot for UI & CLI
    top_miners = [
        {
            "uid": m.uid,
            "hotkey": m.hotkey,
            "active": m.active,
            "incentive": round(m.incentive, 5),
            "consensus": round(m.consensus, 5),
            "trust": round(m.trust, 5),
            "emission_tao": round(m.emission_tao, 6),
            "stake_tao": round(m.stake_tao, 2),
            "axon": f"{m.axon_ip}:{m.axon_port}" if m.axon_port else "unserved",
            "pruning_score": m.pruning_score,
        }
        for m in sorted(miners, key=lambda x: (-x.incentive, -x.emission_rao))[:30]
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
                summary=f"{len(ghost_validators)} validator(s) hold >100 TAO stake but currently earn 0 dividends and 0 validator trust.",
                metric_value=f"{len(ghost_validators)} ghost validator(s)",
                remediation="Verify whether these validators are setting weights out of consensus or failing commit-reveal reveals.",
                affected_uids=[v.uid for v in ghost_validators[:10]],
            )
        )

    # 3. Weight-copying findings
    if weight_copy_pairs:
        sev = "HIGH" if len(weight_copy_pairs) >= 3 or weight_copy_pairs[0].cosine_similarity >= 0.995 else "MEDIUM"
        penalty += 18 if sev == "HIGH" else 10
        affected = sorted({uid for p in weight_copy_pairs for uid in (p.uid_a, p.uid_b)})
        top_p = weight_copy_pairs[0]
        findings.append(
            DiagnosticFinding(
                code="COPY_WEIGHT_MIRRORING",
                severity=sev,
                category="WEIGHT_COPYING",
                title="Potential Validator Weight-Copying / Mirroring Cluster",
                summary=(
                    f"Detected {len(weight_copy_pairs)} validator pair(s) with cosine similarity >=0.96 "
                    f"(highest: UID {top_p.uid_a} <-> UID {top_p.uid_b} at cos={top_p.cosine_similarity:.4f}, "
                    f"Jaccard={top_p.jaccard_overlap:.2f} over {top_p.shared_targets} targets)."
                ),
                metric_value=f"{len(weight_copy_pairs)} pair(s), max cos = {top_p.cosine_similarity:.4f}",
                remediation="Enable or lengthen `commit_reveal_weights_enabled` + `commit_reveal_period`, and tune `liquid_alpha_enabled` to penalize delayed weight copiers.",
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
    )
