# TensorTrace

**Live Bittensor Subnet Consensus, Weight-Anomaly & Emission Debugger**
*Submission for 2026 Bittensor Global Hackathon — Track 2: Developer Tools & Infrastructure*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20external%20(stdlib)-brightgreen.svg)](#architecture)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Problem Statement

Bittensor subnet owners, validators, and developers currently face two painful operational blind spots:

1. **Silent Consensus & Economic Degradation**: Stake concentration (Nakamoto-51 = 1), stale validators silently dropping out of weight updates, Yuma Trust-vs-Consensus clipping, and validator weight-copying clusters are buried inside raw SCALE-encoded Subtensor runtime payloads.
2. **Opaque Weight-Update Failures**: When `set_weights`, `commit_weights`, `reveal_weights`, or `serve_axon` fail on Finney or Testnet (`SettingWeightsTooFast`, `CommitRevealEnabled`, `IncorrectWeightVersionKey`, `WeightVecLengthIsLow`, `MaxWeightExceeded`, `NoValidatorPermit`), developers must cross-reference multiple on-chain hyperparameters and metagraph fields manually.
3. **Heavy Tooling Friction**: Existing Bittensor SDK stacks pull large dependency trees that frequently break on fresh developer environments or CI runners.

## Solution: TensorTrace

**TensorTrace** is a **zero-dependency, pure-Python** CLI and self-contained interactive Web Explorer that connects directly to live **Bittensor Finney Mainnet** and **Bittensor Testnet** Subtensor JSON-RPC endpoints, decodes Subtensor runtime `v602` SCALE payloads natively, and provides:

- **Real-Time Multi-Subnet Radar**: Decodes all live dynamic subnets (`subnetInfo_getAllDynamicInfo`) with TAO pool reserves, alpha spot prices, TAO/block emissions, and epoch countdowns.
- **Consensus & Adversarial Security Engine**:
  - **Decentralization & Cartel Risk**: Nakamoto Coefficient (`33%` & `51%`), Herfindahl-Hirschman Index (`HHI`), Gini coefficient, Top-3 stake share, and Single-Validator SPOF detection — denominated accurately in **dTAO Subnet Alpha (`α`)** with live TAO spot equivalents.
  - **Validator Liveness & Stale-Weight Monitor**: Tracks `current_block - last_update` against `tempo` and `weights_rate_limit`, flagging stale and zero-dividend "ghost" validators.
  - **Burn-Debiased Weight-Copying & Clone Detector**: Automatically identifies **dTAO owner/sink burn UIDs** (e.g., SN1 UID 248 burning 59.2%, SN8 UID 117 burning 95.3%, SN18 UID 200 burning 63.8%) and strips burn weights before computing pairwise **Cosine Similarity** and **Jaccard Overlap**, separating genuine **bit-for-bit u16 vector clones** from burn-rate consensus.
  - **Yuma Pre-Clip Alignment & Emission Drift Radar**: Reconstructs pre-clipping stake-weighted validator scores from the live SCALE weight matrix $W_{ij}$ to detect $\kappa$-clipped neurons and Incentive-vs-Emission drift without false positives from Yuma v2's zeroed legacy `trust` field.
  - **Subtensor v602 Hyperparameter Audit**: Checks Commit-Reveal (`CRv3`/`CRv4`), `weights_rate_limit > tempo` misconfigurations, `liquid_alpha`, `yuma_version`, and subnet activation status.
- **Interactive Weight-Update Pre-Flight Simulator & Error Debugger**: Validates `set_weights` / `commit_weights` / `commit_timelocked_mechanism_weights` / `reveal_weights` / `serve_axon` against live chain state, computes exact `WeightsRateLimit` block countdowns, decodes raw `SubtensorModule` error variants (`SettingWeightsTooFast`, `CommittingWeightsTooFast`, `CommitRevealEnabled`, `NeuronNoValidatorPermit`, `IncorrectWeightVersionKey`, etc.), and generates ready-to-run SDK fixes.
- **Live Block Extrinsic Inspector**: Decodes signed (including RFC-0078 `CheckMetadataHash` hardware-wallet txs) & inherent extrinsics directly from recent Finney/Testnet blocks (`SubtensorModule.commit_timelocked_mechanism_weights` with Drand `reveal_round`, `set_mechanism_weights`, `serve_axon`, `remove_stake` in Alpha, `feed_tao_usd_price`, `claim_root_with_hotkey`, `Drand`, `MevShield`).
- **Dual-Mode Reproducibility (`LIVE RPC` + `VERIFIED SNAPSHOT`)**: Runs against live public Finney/Testnet RPC out of the box, AND bundles verified live snapshots captured on `2026-12-25` with exact block hashes so judges can audit deterministically even offline — with an explicit `LIVE RPC` vs `VERIFIED SNAPSHOT` badge across CLI, API, and Web UI.

---

## Architecture

```text
+-------------------------------------------------------------------+
|               TensorTrace CLI & Web Explorer (Port 8765)          |
|  - tensortrace overview / inspect / blocks / debug-tx / serve     |
|  - Self-contained Dark-Mode Web UI (zero CDN deps, SVG charts)    |
+------------------------+-------------------------+----------------+
                         |                         |
                         v                         v
+-----------------------------------+   +---------------------------+
|  Consensus & Security Engine      |   | Weight-Tx Pre-Flight      |
|  (tensortrace/analyzer.py)        |   | Debugger (debugger.py)    |
|  - Nakamoto 33/51, HHI, Gini      |   | - Commit-Reveal checks    |
|  - Cosine Weight-Copy Detector    |   | - Exact Rate-Limit ETA    |
|  - Validator Liveness / Ghost     |   | - VersionKey / Bounds     |
|  - Trust vs Consensus Divergence  |   | - Subtensor Error Catalog |
+------------------------+----------+   +-------------+-------------+
                         |                            |
                         +-------------+--------------+
                                       v
+-------------------------------------------------------------------+
|        Subtensor JSON-RPC Client & Pure-Python SCALE Codec        |
|        (tensortrace/rpc.py  +  tensortrace/scale.py)              |
|  - Zero external runtime dependencies (Python 3.10+ stdlib only)  |
|  - SS58 (prefix 42, BLAKE2b-512, Base58), Compact<T>, I32F32/I96F32|
|  - Decodes DynamicInfo, HyperparamsV2, NeuronInfo, BlockExtrinsics|
+-------------------------+------------------------+----------------+
                          |                        |
          LIVE RPC        v                        v  OFFLINE / CI
  +-------------------------------+    +----------------------------+
  | Finney Mainnet & Testnet RPC  |    | Verified Live Snapshots    |
  | entrypoint-finney.opentensor  |    | snapshots/finney_*.json    |
  | test.finney.opentensor.ai     |    | snapshots/testnet_*.json   |
  +-------------------------------+    +----------------------------+
```

---

## Live Chain Verification Proofs (Captured `2026-12-25`)

TensorTrace was verified directly against live Bittensor Subtensor `specVersion 602` nodes:

| Network | Mode | Block Height | Verified Block Hash | Subnets Decoded |
| :--- | :--- | ---: | :--- | ---: |
| **Finney Mainnet** (`entrypoint-finney.opentensor.ai`) | `LIVE RPC` | `#9,798,764` | `0x27b8c343e7976c1b0a048136117ad102280f75be98c1168beb4dd8305fc09ded` | **144** |
| **Bittensor Testnet** (`test.finney.opentensor.ai`) | `LIVE RPC` | `#8,737,123` | `0x7bba4e46192c86a6f3053fcda2e188916b8fbe01724a77ca943f5dcb3db7ab69` | **782** |

### Real Finney Mainnet Diagnostics Uncovered Today (`#9,798,764`)

| Subnet | Name | Neurons | Validators | Nakamoto-51 | HHI | Stale Vals | dTAO Burn Sink | De-Burned Copy Pairs (Exact Clones) | Commit-Reveal | Health Score |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | ---: |
| **SN1** | Apex | 256 | 11 | 1 | 0.615 | 3 | UID 248 (`59.2%`) | 25 (**6 exact** u16 clones) | Enabled | 35 / 100 (F) |
| **SN3** | Teutonic | 1,329 | 1 | 1 (SPOF) | 1.000 | 0 | — | 0 | Disabled | 52 / 100 (D) |
| **SN4** | Targon | 256 | 15 | 1 | 0.563 | 6 | — | 25 (**25 exact** u16 clones) | Enabled | 29 / 100 (F) |
| **SN8** | Vanta | 256 | 14 | 1 | 0.722 | 3 | UID 117 (`95.3%`) | 25 (**21 exact** u16 clones) | Enabled | 43 / 100 (D) |
| **SN18** | Zeus | 257 | 6 | 1 | 0.691 | 1 | UID 200 (`63.8%`) | 6 (**3 exact** u16 clones) | Enabled | 49 / 100 (D) |
| **SN19** | blockmachine | 256 | 14 | 1 | 0.424 | 6 | — | 25 (**21 exact** u16 clones) | Disabled | 19 / 100 (F) |

Live decoded Finney extrinsics in blocks `#9,798,759–#9,798,764` included `SubtensorModule.commit_timelocked_mechanism_weights` (CRv4 Drand rounds `#35,128,901–#35,129,997` across SN1, SN7, SN8, SN16, SN49, SN65), `SubtensorModule.set_mechanism_weights` (SN9, SN50, SN90, SN110), `SubtensorModule.serve_axon` (SN79), `SubtensorModule.remove_stake` (SN22 Alpha unstakes), `SubtensorModule.claim_root_with_hotkey`, `SubtensorModule.feed_tao_usd_price` (`$171.29`), `Drand`, and `MevShield`.

---

## Quickstart (< 10 Seconds, Zero Dependencies)

Requires only **Python 3.10+** — no `pip install` of heavy SDKs or Rust toolchains needed.

```bash
git clone <repo-url>
cd tensortrace

# Optional editable install to expose the `tensortrace` command globally
pip install -e . --no-build-isolation
```

### 1. Launch the Interactive Web Explorer

```bash
# Connects to LIVE Finney Mainnet (switchable in UI to Testnet or Verified Snapshots)
python -m tensortrace serve --port 8765

# Or run 100% offline against the verified Finney snapshot
python -m tensortrace serve --network snapshot --port 8765
```

Open **http://127.0.0.1:8765** in your browser.

### 2. CLI Commands

```bash
# Live network overview (top 20 subnets by TAO reserve)
python -m tensortrace overview --network finney --top 20

# Live Bittensor Testnet overview
python -m tensortrace overview --network testnet --top 15

# Deep consensus, decentralization & weight-copying audit on SN1
python -m tensortrace inspect 1 --network finney

# Pre-flight weight-update failure debugger (checks CRv3, rate limit, version_key, permit)
python -m tensortrace debug-tx 1 --network finney --action set_weights --uid 252 --version-key 0

# Decode raw SubtensorModule error names with live hyperparam context
python -m tensortrace debug-tx 1 --network snapshot --error SettingWeightsTooFast

# Decode live SubtensorModule extrinsics from the latest 5 Finney blocks
python -m tensortrace blocks --network finney --count 5 --subtensor-only

# Capture a fresh verified snapshot at any time
python -m tensortrace snapshot --network finney --netuids 1,3,4,8,18,19

# Run the automated end-to-end walkthrough demo
python scripts/demo.py --network finney --netuid 1
```

All CLI commands support `--json` for CI pipelines, alerting bots, and downstream tooling.

---

## REST API Endpoints

When running `python -m tensortrace serve`, TensorTrace exposes a clean JSON API:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status and version |
| `GET` | `/api/overview?network=finney` | Live chain head + all dynamic subnets |
| `GET` | `/api/subnet/{netuid}?network=finney` | Full consensus, liveness, weight-copying & divergence report |
| `GET` | `/api/blocks?network=finney&count=5` | Decoded recent block extrinsics |
| `POST` | `/api/debug-tx` | Pre-flight validator transaction simulator & error decoder |
| `GET` | `/api/error-catalog` | Built-in `SubtensorModule` error knowledge base |

---

## Running Tests

```bash
# Run full suite (unit tests + snapshot CLI/HTTP tests + live Finney & Testnet RPC integration tests)
pytest -v

# Run 100% deterministic offline test suite (no internet required)
TENSORTRACE_OFFLINE=1 pytest -v
```

---

## Project Disclosure & License

- **Author**: LessonF (`lesson-f`)
- **Codebase**: 100% original code built from scratch for the 2026 Bittensor Global Hackathon (Track 2).
- **License**: [MIT](LICENSE)
