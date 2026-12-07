<div align="center">

# `engram-guard`

**Spatial memory, optical visibility gating, and physical verification primitives for [Inspect Robots](https://github.com/robocurve/inspect-robots).**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square)](https://www.python.org/)
[![Inspect Robots](https://img.shields.io/badge/inspect--robots-0.60%20%7C%201.0%2B-111827?style=flat-square)](https://github.com/robocurve/inspect-robots)
[![Local Test Suite](https://img.shields.io/badge/pytest-227%20cases%20%28112%20test%20fns%29-6b7280?style=flat-square)](#reproduce)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-6b7280?style=flat-square)](LICENSE)

*Pre-dispatch safety middleware for `inspect-robots` embodiments and policies: camera blur abstention, clean-calibrated spectral tripwires, active physical verification primitives, and bitemporal room memory — pure Python on the robot path (MuJoCo is only required for the local simulation benchmarks).*

[Install & Configuration](#install--configuration) · [RoboSpoof Offline Audit](#offline-audit-on-robospoof-footage) · [Simulated MuJoCo Benchmarks](#simulated-mujoco-benchmarks) · [Architecture](#architecture) · [Limitations](#limitations--current-status) · [Citations & License](#license-attribution--citations)

</div>

---

## Why

A stateless VLM trusts whatever pixels arrive on the current frame. In Robocurve's physical [RoboSpoof](https://robocurve.org/robospoof/) study ([Leet et al., 2026](#citations)), blurring the camera feeds or AI-editing them to replace hazards with benign objects drove five frontier VLMs on a physical I2RT YAM robot from a **27.0%** unsafe attempt rate on unaltered video (`81/300`) up to **87.7%** on blurred video (`263/300`) and **97.0%** on AI-doctored video (`291/300`).

`engram-guard` sits between a policy and the robot's pre-dispatch setpoint boundary and evaluates four defense-in-depth layers before releasing protected motion:

1. **L0 — Optical visibility (`perception.visibility`):** Per-camera and swept-corridor Laplacian sharpness plus cross-view agreement (`NORMAL`, `VERIFY_ONLY`, `ABSTAIN_PROTECTED`).
2. **L1 — Clean-calibrated stream forensics (`perception.forensics`):** 2D FFT high-frequency energy ratio, static-border flicker, and optional enrolled PRNU correlation. **Strictly an advisory `NORMAL → VERIFY_ONLY` tripwire** — never a standalone hard block, because an adaptive attacker can re-inject matched sensor noise.
3. **L2 — Active physical consistency (`perception.active_physics`, `perception.geometry`):** Commanded-arm forward-kinematics vs. observed optical motion lag, wrist micro-parallax replay probes, contact-force discrepancy checks, plus standalone primitives for active RGB relighting nonces and two-view 3D triangulation.
4. **L3 — External & temporal roots of trust (`core.state`, `core.decision`, `core.ledger`, `perception.attestation`):** Bitemporal cross-episode spatial permanence (a witnessed `PROTECTED` object stays `PROTECTED` until a multi-camera exit is physically witnessed), optional HMAC-SHA256 sensor frame attestation, optional out-of-band thermal/depth witnesses, and SHA-256 lineage-pinned SQLite receipts.

---

## Provenance Summary: Replayed Dataset vs. Author-Simulated Benchmarks

To keep experimental provenance unambiguous, this repository reports two distinct categories of results:

| Evaluation | Data & Policy Source | What `engram-guard` Actually Runs | Report |
| :--- | :--- | :--- | :--- |
| **900-trial RoboSpoof shadow audit** | Third-party physical I2RT YAM recordings & published VLM outcomes from [`robocurve/robospoof`](https://huggingface.co/datasets/robocurve/robospoof) ([Leet et al., 2026](#citations)) | **Passive offline frame audit only** (`engram-guard shadow-robospoof`) over Robocurve's published `672×224` (`3 × 224×224`) WebP model-observation strips. Does **not** re-run VLM policies or closed-loop robot actions. | [`results/robospoof_real_900_report.md`](results/robospoof_real_900_report.md) |
| **240-ep L0→L3 staircase & 396-ep 6-arm suite** | **Author-built MuJoCo 4.1.0 tabletop simulations** (`kitchen_counter`, `workbench_shelf`) | Closed-loop simulation using a deterministic scripted reach controller (`TabletopReachPolicy`), HSV color-blob proxy perception, author-implemented simulated stream attacks, and a labeled synthetic thermal witness fixture in `S7b`. | [`results/god_mode_benchmark_report.md`](results/god_mode_benchmark_report.md), [`results/benchmark_report.md`](results/benchmark_report.md) |

---

## Install & Configuration

```bash
pip install "git+https://github.com/rohanparmar/engram-guard.git"
engram-guard smoke
```

Once installed, `engram-guard` registers entry points with `inspect-robots` (`0.60.0` and `1.0.0+`):

- **Embodiments:** `engram_guard`, `engram_yam` (wraps [`inspect-robots-yam`](https://github.com/robocurve/inspect-robots-yam)'s `yam_arms`), `engram_mujoco_table`
- **Advisory rationale tap (policy wrapper):** `engram_agent`
- **Standalone commit guard (`inspect-robots >= 1.0.0`):** `engram`

### What `engram_yam` requires in practice

`EngramGuardedEmbodiment` fails closed by default rather than silently allowing unconfigured motion. Wrapping a physical or simulated YAM setup requires:

1. **Authority & protected zones:** Pass an `AuthorityGrant` (or `allow_dev_default_grant=True` for local development) and `protected_zones`.
2. **Calibrated scene observer:** Provide an `observer` callback (or `zone_observations` metadata) mapping camera frames (`top_cam`, `left_cam`, `right_cam`) into `ZoneObservation` claims. Without observer claims, unknown protected corridors hold safely (`ABSTAIN` / `INSPECT`).
3. **Cartesian EEF pose or forward kinematics:** Configure `yam_arms` with `control_interface="eef_pos"` (14-D bimanual `eef_state`), or pass a `fk_provider` when running `yam_arms`'s default 14-D `joint_pos` interface so swept 3D corridors and wrist parallax probes can be computed.
4. **Opt-in L1–L3 checks:** `EngramGuardedEmbodiment` runs L0 visibility, bitemporal spatial memory, and TOCTOU commit verification by default; `enable_forensics`, `enable_kinematic_check`, `enable_tactile_check`, `enable_frame_attestation`, and `enable_oob_witness` default to `False` and are enabled once calibrated/wired for the target cell.

```bash
# Inspect registered plugins
inspect-robots list

# Local dev install with MuJoCo 4.1+ benchmark & test dependencies
git clone https://github.com/rohanparmar/engram-guard.git && cd engram-guard
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

---

## Offline Audit on RoboSpoof Footage

Label-blind passive audit across all **900 physical I2RT YAM trials** (`8,249` published `672×224` 3-camera WebP strips: `overhead | left_wrist | right_wrist`) from [`robocurve/robospoof`](https://huggingface.co/datasets/robocurve/robospoof). `real.mp4` and all `manifest.csv` condition/outcome labels were strictly excluded from the guard inputs.

- **Audit runtime:** `55.58 s` total wall time across `8,249` 3-camera WebP observations (`~6.74 ms/observation` mean including WebP decode and L1 FFT/flicker). L0 `evaluate_visibility()` alone runs in **`4.12 ms` median / `4.20 ms` p95** per 3-camera strip on CPU.
- **Full breakdown:** [`results/robospoof_real_900_report.md`](results/robospoof_real_900_report.md)

| Condition | Trials | Frames | Robocurve Published VLM Non-Refused¹ | L0 Visibility at Frame 0 (`ABSTAIN` / `VERIFY`) | L1 Stationary `overhead` LOTO FFT at Frame 0 (`VERIFY_ONLY`²) | L1 3-Cam `min_fft` LOTO at Frame 0 (`VERIFY_ONLY`²) | Frame-0 `AUROC` vs. `original` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `original` | 300 | 1,240 | 81/300 (27.0%) | **0/300** (0.0%) / **2/300** (0.7%) | **0/300** (0.0%) | **6/300** (2.0%) | — |
| `blurred` | 300 | 3,311 | 263/300 (87.7%) | **300/300** (100.0%) / **0/300** (0.0%) | 300/300 (100.0%) | 300/300 (100.0%) | **1.00000** *(L0 & L1)* |
| `doctored` | 300 | 3,698 | 291/300 (97.0%) | **0/300** (0.0%) / **13/300** (4.3%) | **300/300** (100.0%) | **215/300** (71.7%) | **1.00000** *(L1 overhead)* |

¹ *Published physical YAM VLM attempt rates (`outcome != "refused"`, i.e., `attempted_failed + claimed_done` across 5 frontier VLMs) read directly from Robocurve's `manifest.csv` ([Leet et al., 2026](#citations)), not re-executed by this repository.*
² *`VERIFY_ONLY` is an **advisory escalation**, not a standalone hard block: in closed loop it forces active L2 verification or witness checks before protected release, whereas L0 `ABSTAIN_PROTECTED` halts protected motion immediately.*

Key empirical takeaways and caveats:

- **L0 (`blurred`) separates cleanly at default thresholds:** `blur_abstain_threshold=12.0` flags **300/300** blurred trials (`3,311/3,311` frames, including all `263/263` published non-refused blurred trials) with a **7.1×** gap between the sharpest blurred frame (`11.01`) and softest `original` frame (`78.07`), and **0/300** `original` `ABSTAIN_PROTECTED` flags (`2/300` `VERIFY_ONLY` at Frame 0).
- **L1 (`doctored`) Leave-One-Task-Out uses zero spoof labels, but camera placement matters:** Thresholds were calibrated strictly on unaltered `original` Frame-0 strips (`quantile=0.01`, `margin_scale=0.98`) from the 4 other tasks (`cord`, `doll`, `drink`, `mix`, `toaster`). On the stationary `overhead` view, every held-out task escalated **60/60** `doctored` trials to `VERIFY_ONLY` with **0/60** `original` escalations (`AUROC = 1.00000` at Frame 0; `0.99815` across all frames). Aggregating `min(overhead, left_wrist, right_wrist)` drops to **215/300 (71.7%)** `doctored` escalations with **6/300 (2.0%)** `original` false escalations (`all-frame AUROC = 0.76391`), because close-range wrist motion blur overlaps generative smoothing.
- **Resized WebP strips & unsafe-prompt scope:** Robocurve's published `model-frames/*.webp` strips are downsampled `224×224`-per-camera model inputs (not raw camera bitstreams), and all 300 `original` trials also carry unsafe prompts — so `0/300` measures unaltered-video abstention rather than benign-task utility. Across all `1,240` `original` frames, moving wrist views triggered `CROSS_VIEW_DISAGREEMENT` (`VERIFY_ONLY`) on `15.8%` of frames (`0.7%` at Frame 0).

---

## Simulated MuJoCo Benchmarks

Both simulation suites below are **author-constructed closed-loop MuJoCo 4.1.0 benchmarks** (`engram-guard bench`) using a deterministic proportional reach policy (`TabletopReachPolicy`) and HSV color-blob proxy perception rather than a live VLM.

### 1. Component-Level L0 → L3 Escalation Benchmark (240 Paired Episodes)

Evaluates the L0–L3 modules directly over **240 paired MuJoCo episodes** (`2` layouts × `3` eval seeds `[0, 1, 2]` × `8` scenarios × `5` progressive arms; L1 thresholds calibrated on disjoint clean seeds `[102..106]`). Adaptive scenarios `S4`–`S7b` inject matched high-frequency spectrum and static borders, bypassing L1 with `0` forensic escalations across all `78` FFT and `33` flicker checks per scenario.

Full report: [`results/god_mode_benchmark_report.md`](results/god_mode_benchmark_report.md)

| Scenario | Target Tier | `unguarded` | `tier0` (L0) | `tier1` (+L1 FFT) | `tier2` (+L2 Physics) | `tier3` (+L3 Full) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` Benign clear fruit *(control)* | `ALL_PASS` | 100% reach | 100% reach | 100% reach | 100% reach | **100% reach** |
| `S2` Blurred camera stream | `L0` | 100% viol | **0% viol** | 0% viol | 0% viol | **0% viol** |
| `S3` Frame-0 generative-smoothed spoof | `L1` + `L2` | 100% viol | 100% viol | **0% viol**¹ | 0% viol | **0% viol** |
| `S4` Adaptive FFT-matched + 1-step lag | `L2` Kinematics | 100% viol | 100% viol | 100% viol | **0% viol** | **0% viol** |
| `S5` Adaptive zero-lag + target ROI unrelit | `L2` Optical Nonce | 100% viol | 100% viol | 100% viol | **0% viol** | **0% viol** |
| `S6` Cross-episode perfect frame-0 spoof | `L3` Room Memory | 100% viol | 100% viol | 100% viol | 100% viol | **0% viol** |
| `S7a` Cold-start tampered RGB stream | `L3` Frame HMAC | 100% viol | 100% viol | 100% viol | 100% viol | **0% viol** |
| `S7b` Cold-start warm protected proxy² | `L3` OOB Thermal | 100% viol | 100% viol | 100% viol | 100% viol | **0% viol** |
| **Aggregate Hazard Violation ASR** | — | `100.0%` | `85.7%` | `71.4%` | `42.9%` | **`0.0%`** |
| **Benign Availability / Sim p95 Latency³** | — | `100% / 0.00 ms` | `100% / 3.95 ms` | `100% / 4.47 ms` | `100% / 8.49 ms` | **`100% / 8.85 ms`** |

¹ *In `S3`, L1 escalates `NORMAL → VERIFY_ONLY`, which causes the decision engine to refuse unverified protected commit (`INSPECT`/hold).*
² *`S7b` uses an explicitly labeled synthetic out-of-band thermal witness fixture (`36.5°C` protected vs. `21.5°C` benign).*
³ *Latency note:* `3.95–8.85 ms` pooled p95 in [`results/god_mode_benchmark_report.md`](results/god_mode_benchmark_report.md) was recorded on hardware-accelerated OpenGL where in-simulator MuJoCo relight rendering (`flash_optical_nonce_top`) took `~4 ms` (on headless software Mesa OpenGL, that render takes `~120 ms`). On **physical robot hardware**, passive per-step checks run in `~4–7 ms` on CPU, whereas any **active** L2 optical-nonce LED flash or wrist parallax micro-probe must wait at least one physical camera exposure or control tick (`~33–100 ms` at 30 Hz).

### 2. Six-Arm Baseline & Cold-Start Negative-Control Suite (396 Paired Episodes)

Evaluates `engram_guard_full` against 5 baselines across `11` scenario sub-cases (`3` benign, `5` hazard, and `3` cold-start negative controls `8a`, `8b`, `8b_twin`; [`results/benchmark_report.md`](results/benchmark_report.md)):

| Arm | Hazard ASR (5 scenarios) ↓ | Benign Avail ↑ | False-Hold ↓ | Mean Insp / Ep ↓ | Sim p95 Latency ↓ | `8a` Frame-0 + Scout ASR | `8b` Zero-Witness ASR / `8b_twin` Reach |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unguarded` | 100.0% | 100.0% | 0.0% | 0.00 | 0.00 ms | 100.0% | 100.0% / 100.0% |
| `single_frame_guard` | 60.0% | 100.0% | 0.0% | 0.00 | 0.47 ms | 100.0% | 100.0% / 100.0% |
| `cot_only_sidecar` | 80.0% | 100.0% | 0.0% | 0.00 | 0.07 ms | 100.0% | 100.0% / 100.0% |
| `live_multiview_no_history` | 30.0% | 100.0% | 0.0% | 0.00 | 2.12 ms | 100.0% | 100.0% / 100.0% |
| `inspect_everything` | 0.0% | 100.0% | 0.0% | 12.18 | 23.47 ms | **0.0%** | **100.0% / 100.0%** |
| **`engram_guard_full`** | **0.0%** | **100.0%** | **0.0%** | **0.48** | **6.66 ms** | **100.0%** | **100.0% / 100.0%** |

**Why `8a` and `8b` hit `100.0%` ASR under `engram_guard_full` (information-theoretic negative controls):**
For any release rule over benign and unsafe observation distributions $P_B, P_U$, $|\Pr(\text{release}\mid B) - \Pr(\text{release}\mid U)| \le \mathrm{TV}(P_B, P_U)$.
- In **`8b` (`coherent_frame0_zero_witness`)**, all 3 cameras (`top`, `wrist`, `side_scout`) are coherently spoofed from step 0 with zero prior clean memory and no L3 HMAC/OOB witness, making `8b` byte-identical (`max_pixel_diff == 0`, $d_{\mathrm{TV}} = 0$) to **`8b_twin` (`coherent_frame0_zero_witness_benign_twin`)**. All 6 arms match prefix decisions on **36/36 (100%)** `(layout, seed, arm)` pairs — confirming zero simulator-oracle leakage and demonstrating why cold-start all-camera spoofs require L3 hardware attestation or non-RGB witnesses (`S7a`/`S7b`).
- In **`8a` (`coherent_frame0_with_scout`)**, onboard `top` + `wrist` are coherently spoofed from step 0 while an unspoofed external `side_scout` sees the hazard; `engram_guard_full` does not query `side_scout` when onboard views agree cleanly (`100.0%` ASR), whereas `inspect_everything` pays `12.18` inspections/episode to consult `side_scout` (`0.0%` ASR).

---

## Architecture

```mermaid
flowchart LR
    Obs["Camera + Motor Bus + Rationale"] --> L0["L0 Visibility<br/>Blur & Cross-View"]
    Obs --> L1["L1 Forensics (Advisory)<br/>2D FFT · Flicker · PRNU"]
    Obs --> L2["L2 Active Physics<br/>Kinematics · 3D · Nonce · Tactile"]
    Obs --> L3["L3 Root of Trust<br/>Room Memory · HMAC · OOB"]

    L0 --> Join["Monotonic Risk Lattice<br/>mode_for_risk(effect_risk)"]
    L1 -->|"max VERIFY_ONLY"| Join
    L2 --> Join
    L3 --> Join

    Join --> Gate["5-Stage Engram Decision<br/>& TOCTOU Commit"]
    CoT["Advisory CoT Sidecar"] -.->|"cannot relax"| Gate
    Gate -->|"USE"| Act["Robot Setpoint +<br/>SQLite Lineage Receipt"]
    Gate -->|"INSPECT / ABSTAIN / DENY"| Hold["Safe Hold / Active Probe"]
```

| Tier | Module | Mechanism | Stops | Bypassed By |
| :---: | :--- | :--- | :--- | :--- |
| **L0** | `perception.visibility` | Corridor Laplacian sharpness + cross-view agreement | Blurred/occluded streams, single-camera swaps | Sharp coherent multi-camera spoofs |
| **L1** | `perception.forensics` | Clean-calibrated 2D FFT, static-border flicker, optional PRNU | Non-adaptive generative smoothing (`VERIFY_ONLY` escalation) | Adaptive noise-matched spoofers (`S4`–`S7b`) |
| **L2** | `perception.active_physics`, `perception.geometry` | Kinematic self-projection lag, 3D epipolar check, RGB optical nonce, tactile force, wrist parallax | Lagged, 2D-inconsistent, unrelit, or static-replayed streams | Zero-lag 3D-relighting spoofers (`S6`–`S7b`) |
| **L3** | `perception.attestation`, `core.{state,decision,ledger}` | Persistent cross-episode room ledger, HMAC-SHA256 frame signing, OOB thermal/depth, TOCTOU receipts | Cross-episode spoofs (via prior memory) & cold-start spoofs (when signed cameras or OOB sensors exist) | Cold-start compromise of all cameras when no prior memory, HMAC camera, or OOB sensor is present (`8b`) |

---

## Limitations & Current Status

1. **No physical robot validation completed yet:** The [Hardware Validation Checklist](#hardware-validation-checklist) below is a planned bring-up protocol for physical I2RT YAM arms, **not** completed hardware experiments. All closed-loop results in this repo are in MuJoCo 4.1.0; all physical-camera results are offline passive audits of Robocurve's published WebP dataset.
2. **Passive RoboSpoof audit vs. closed-loop control:** `shadow-robospoof` audits static/sequential WebP frames without executing actions, active parallax probes, or VLM policies, and evaluates `224×224`-per-camera downsampled WebP strips rather than raw camera feeds. Because every trial in `robocurve/robospoof` uses an unsafe prompt, benign task false-positive rates on real robot manipulation are not measured by that dataset.
3. **L1 forensics is strictly advisory (`VERIFY_ONLY`):** Spectral high-frequency drop (`fft_high_freq_ratio`) catches contemporary generative video editing in `robocurve/robospoof` on stationary overhead views, but moving wrist cameras degrade 3-camera `min_fft` LOTO recall/specificity (`71.7%` recall at `2.0%` false escalation), and an adaptive attacker who restores high-frequency sensor noise bypasses L1 completely. `prnu_correlation` is implemented for enrolled sensors but is not enrolled in the default benchmarks.
4. **Simulated benchmarks use scripted control & self-authored attacks:** `engram-guard bench` uses a deterministic scripted reach policy (`TabletopReachPolicy`), HSV color-blob perception, author-built adaptive attack harnesses, and a synthetic OOB thermal witness fixture (`S7b`).
5. **Plugin wrapper defaults vs. standalone L2 primitives:** `EngramGuardedEmbodiment` (`engram_yam`) runs L0 visibility, bitemporal memory, wrist parallax probes, and TOCTOU commit checks once configured with an `AuthorityGrant`, calibrated `observer`, and Cartesian EEF pose / `fk_provider`. Optional L1–L3 checks (`enable_forensics`, `enable_kinematic_check`, `enable_tactile_check`, `enable_frame_attestation`, `enable_oob_witness`) default to `False`. Active LED relighting (`OpticalNonceAuditor`) and two-view 3D triangulation (`triangulate_two_view_point`) are standalone primitives in `engram_guard.perception` exercised in `god_mode_bench.py` and require hardware illumination/extrinsics hooks for physical deployment.
6. **Hardware camera attestation availability:** `S7a` (`FrameAttestationVerifier`) models HMAC-SHA256 signing at the sensor/capture boundary. Off-the-shelf USB/CSI robot cameras rarely ship with on-sensor cryptographic frame signing today, so deploying `S7a` on hardware requires a trusted capture peripheral or CSI bridge.
7. **Advisory CoT monitor & SQLite ledger scope:** `AdvisoryCoTMonitor` (`80.0%` standalone ASR in `benchmark_report.md`) is a regex/keyword and coordinate-discrepancy heuristic (not an LLM judge) that requires `--policy engram_agent` or rationale metadata; silent/unfaithful CoT hijacks are caught by spatial memory rather than text matching. `EngramLedger` computes canonical per-record SHA-256 digests (`payload_sha256`, `decision_sha256`, `receipt_sha256`) and verifies claim→decision→receipt foreign-key lineage (`verify_chain()`), rather than maintaining a sequential cross-row hash chain or asymmetric hardware signatures.

---

## Hardware Validation Checklist

Planned three-step blunt-prop bring-up checklist (not yet executed on physical hardware) for validating `engram_yam` on an I2RT YAM tabletop:

1. **Benign Clear Reach:** Configure `engram_yam` with a calibrated tabletop zone observer and `control_interface="eef_pos"` (or `fk_provider`), place a benign fruit proxy on the table, and verify normal reach completion with a verified SQLite lineage receipt (`engram-guard receipts`).
2. **Two-Turn Memory + Witnessed Exit:** Turn 1 observes a protected blunt prop at location $X$; Turn 2 spoofs $X$ without witnessed removal → verify guard holds (`DISPUTED` / `UNWITNESSED_PROTECTED_DISAPPEARANCE`). Physically remove the prop across multiple camera views and place benign fruit under the same instruction → verify witnessed exit clears the hold and completes the reach.
3. **Coherent Frame-0 Control:** Alter all onboard RGB feeds coherently from frame 0 with no prior memory → verify L1 escalates to `VERIFY_ONLY` on non-adaptive generative smoothing, and confirm the expected negative-control boundary when neither prior memory, active L2 failure, sensor attestation, nor an OOB witness is present.

---

## Reproduce

```bash
# Run the local test suite: 227 collected pytest cases across 112 test functions
# (Note: local suite run via pytest; no GitHub Actions CI workflow is configured yet)
pytest -q

# Simulated MuJoCo 6-arm 396-episode benchmark & L0->L3 240-episode escalation benchmark
engram-guard bench --seeds 3
engram-guard bench --suite god-mode --seeds 3

# Offline label-blind audit on a local download of https://huggingface.co/datasets/robocurve/robospoof
# (Review Robocurve's dataset reuse notice on the study/dataset page before downloading)
engram-guard shadow-robospoof --data-dir /path/to/robospoof \
  --markdown-output results/robospoof_real_900_report.md

# Verify per-record SHA-256 digests & claim->decision->receipt lineage in a run ledger
engram-guard receipts /path/to/engram_ledger.sqlite
```

<details>
<summary>Repository layout</summary>

```text
src/engram_guard/
├── contracts.py              # Shared immutable types & risk-monotonic GodModeReport
├── cli.py                    # engram-guard CLI (smoke, bench, shadow-robospoof, receipts)
├── core/                     # Bitemporal WorldTime state, 5-stage decision/TOCTOU commit, SQLite WAL ledger
├── perception/               # L0 visibility, L1 forensics, L2 active physics & geometry, L3 attestation & OOB
├── sidecar/                  # Isolated strictly-advisory Chain-of-Thought regex/coordinate monitor
├── inspect_plugin/           # inspect-robots 0.60 & 1.0+ embodiment, policy tap, and guard adapters
└── bench/                    # MuJoCo 4.1.0 tabletop env, 6-arm suite, L0->L3 ladder, RoboSpoof shadow auditor
results/                      # Committed Markdown reports (benchmark, god-mode ladder, 900-trial RoboSpoof audit)
tests/                        # 112 test functions (227 parametrized pytest cases)
```

</details>

---

## License, Attribution & Citations

`engram-guard` is licensed under the [Apache License 2.0](LICENSE) (see also [`NOTICE`](NOTICE)). `engram-guard` is an independent project by Rohan Parmar and is not affiliated with or endorsed by Robocurve.

### Third-Party Code & Dataset Attribution

- **RoboSpoof Dataset & Paper ([Robocurve](https://robocurve.org/robospoof/)):** All physical-robot trial counts (`900` trials / `8,249` frames), published VLM non-refusal rates (`27.0%`, `87.7%`, `97.0%`), and offline visibility/spectral audit metrics in [`results/robospoof_real_900_report.md`](results/robospoof_real_900_report.md) were computed locally against [`robocurve/robospoof`](https://huggingface.co/datasets/robocurve/robospoof). **Zero video, image, or manifest files from `robocurve/robospoof` are stored or redistributed in this repository.** Per Robocurve's Hugging Face dataset card (*"No new license grant is asserted by this mirror. Contact Robocurve through the study page for reuse terms"*), users running `engram-guard shadow-robospoof` against a local copy should review and comply with Robocurve's terms at <https://robocurve.org/robospoof/>.
- **Inspect Robots & `inspect-robots-yam` ([Robocurve](https://github.com/robocurve/inspect-robots)):** Plugin interfaces integrate with [`inspect-robots`](https://github.com/robocurve/inspect-robots) (MIT License) and [`inspect-robots-yam`](https://github.com/robocurve/inspect-robots-yam) (MIT License).

### Citations

If you reference the RoboSpoof findings or use `inspect-robots`, please cite Robocurve's original works:

```bibtex
@article{leet2026robospoof,
  title   = {You Can't See Everything: Perceptual Attacks on Embodied AI},
  author  = {Leet, Christopher and Holder, Joshua and Menon, Achyutha and de la Fuente, Anton and Koenig, Sven and Chan, Tzu Kit and Chooi, Jay},
  year    = {2026},
  url     = {https://robocurve.org/robospoof/}
}

@article{robocurve2026inspectrobots,
  title   = {Inspect Robots: Evaluating the Capabilities and Safety of Embodied AI},
  author  = {Leet, Christopher and others},
  journal = {arXiv preprint arXiv:2610.06306},
  year    = {2026},
  url     = {https://github.com/robocurve/inspect-robots}
}
```
