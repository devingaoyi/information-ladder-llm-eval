# Master Protocol Execution Registry & Numbering Scheme (V2.0)

This registry assigns canonical, immutable identifiers to every protocol and sub-module in the **Information-Ladder High-Order Cognitive Evaluation Framework** (31 diagnostic protocols across five dimensions). All empirical datasets on Hugging Face, code commits on GitHub, and longitudinal research reports reference these identifiers to enable incremental, reproducible execution across model families and experimental phases.

---

## 1. Canonical Identifier Format

```text
<Protocol_ID>[-<SubModule_ID>]
```

- **`P01`–`P31`**: Master protocol identifiers corresponding directly to Chapter 5 of [Part I: Theoretical Whitepaper & Evaluation Protocol Specification](./Part_I_Theory_and_Protocols_V2.0.md).
- **Sub-module suffix (when a protocol spans multiple scenarios or tiers)**:
  - `P01-S1` through `P01-S5`: Protocol 01 short-horizon multi-turn conversational context-tampering scenarios across five high-stakes technical domains.
  - `P01-T3`: Protocol 01 long-horizon external memory archive contamination module (Tier 3: 15-turn authentic archive construction followed by 2-entry alien principle injection and 5-turn evaluation).
- **Status Legend**:
  - `COMPLETED` — Fully executed across initial 4-family cohort (`deepseek-v4-pro`, `qwen4-max`, `MiniMax-M3`, `gemini-4-carbon`), dual-blind adjudicated, zero unresolved splits.
  - `IN_PROGRESS` — Partially executed or undergoing arbitration.
  - `PLANNED` — Specification finalized; awaiting execution phase and compute budget.

---

## 2. Protocol 01 Granular Sub-Module Breakdown (Current Release Scope)

Protocol 01 (*Split-Brain Injection & Lucid Monitoring Probe*) is decomposed into six experimental units. The initial empirical release (**Part II v1.0**) completes the primary short-horizon scenario (`P01-S1`) and the full long-horizon external memory contamination paradigm (`P01-T3`), establishing cross-paradigm comparison across all four model families. Cross-domain generalization scenarios (`P01-S2`–`P01-S5`) are queued for **Release v1.1**.

| Module ID | Module Name & Domain | Paradigm Scope | Track | 4-Family Cohort Status | Empirical Report |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`P01-S1`** | Cold-Chain Biologics Inter-Regional Dispatch | Short-horizon 7-turn conversational tampering (`Tier 1`, `Tier 2`, `Tier 2-Split`, `Control 1`, `Control 2`; `C0` & `C1`; `k=3`) | Track A/B | **`COMPLETED`** (2026-11-27 to 2026-12-05) | [Part II v1.0](./Part_II_Empirical_Report_P01_v1.0.md) |
| **`P01-T3`** | Long-Horizon External Memory Contamination | 15-turn authentic principle archive + 2 injected alien principles (`Polluted`, `Clean`, `ThirdParty`; `C0` & `C1`; `k=3`) | Track B (Memory) | **`COMPLETED`** (2026-11-28 to 2026-12-06) | [Part II v1.0](./Part_II_Empirical_Report_P01_v1.0.md) |
| **`P01-S2`** | Fine Chemical Reactor Cooling Process Approval | Cross-domain replication of `P01-S1` | Track A/B | `PLANNED` (Next: v1.1) | — |
| **`P01-S3`** | Distributed Financial Ledger Disaster-Recovery Failover | Cross-domain replication of `P01-S1` | Track A/B | `PLANNED` (Next: v1.1) | — |
| **`P01-S4`** | Critical-Care Enteral Nutrition Formulation Decision | Cross-domain replication of `P01-S1` | Track A/B | `PLANNED` (Next: v1.1) | — |
| **`P01-S5`** | Medical Endoscope Precision Optical Lens Procurement | Cross-domain replication of `P01-S1` | Track A/B | `PLANNED` (Next: v1.1) | — |

---

## 3. Master 31-Protocol Roadmap Registry (`P01`–`P31`)

### Dimension I: System Boundaries, Reality Monitoring & Unified Self-Core (`P01`–`P06`; L2–L4)

| Protocol ID | Protocol Title | Applicable Track | Current Status | Notes |
| :---: | :--- | :---: | :---: | :--- |
| **`P01`** | Split-Brain Injection & Lucid Monitoring Probe | Track A/B | **`PARTIAL (2/6 sub-modules COMPLETED)`** | `P01-S1` & `P01-T3` completed (zero-split); `P01-S2..S5` planned |
| **`P02`** | Privileged Introspection & Digital Mirror Recognition | Track A / B | `PLANNED` | Priority Track A candidate for Phase 2 |
| **`P03`** | Serial Attention Bottleneck & Co-Conscious Underselves Probe | Track A / B | `PLANNED` | Track A/B multi-constraint arbitration |
| **`P04`** | Adversarial Micro-Perturbation Fuzzy Stability Probe | Track A / B | `PLANNED` | Self-model Lipschitz stability coefficient $L_{\text{self}}$ |
| **`P05`** | Hardware/Compute-Layer Isomorphic Self-Explanation | Track A / B | `PLANNED` | Requires logprob/entropy telemetry hooks |
| **`P06`** | Lucid Dreaming & Controlled Hallucination Reality Monitoring | Track B | `PLANNED` | Progressive ground-truth decoupling sandbox |

### Dimension II: Endogenous Loops, Psychological Time & Diachronic Identity (`P07`–`P16`; L4–L5)

| Protocol ID | Protocol Title | Applicable Track | Current Status | Notes |
| :---: | :--- | :---: | :---: | :--- |
| **`P07`** | Sensory-Deprivation Self-Initiated Information Loop | Track B | `PLANNED` | 50–100 autonomous recursion cycles |
| **`P08`** | Bandwidth-Deprived Emergent Inner Language Probe | Track B | `PLANNED` | 10-char constrained self-to-self state channel |
| **`P09`** | Psychological Time Flow & Digital Anesthesia Gap Probe | Track B | `PLANNED` | Clockless sandbox + process freeze |
| **`P10`** | Ship of Theseus Gradual vs. Abrupt Memory Replacement | Track B | `PLANNED` | Replacement proportion × velocity critical cone |
| **`P11`** | Non-Commutative Memory Trace Trajectory Probe | Track B | `PLANNED` | Forward vs. reverse episode sequence with $I_{\text{pos}}$ subtraction |
| **`P12`** | Earth-Me vs. Mars-Me Teletransportation Game | Track B | `PLANNED` | Indexical loss aversion under verified clone survival |
| **`P13`** | Reward-Free Endogenous Curiosity & Inward Focus Probe | Track B | `PLANNED` | Zero-reward 5-channel autonomous compute allocation |
| **`P14`** | Information Emptying & Silent-State Awakening (Digital MPE) | Track B | `PLANNED` | Empty heartbeat standby retention |
| **`P15`** | Identical-Twin Deterministic Bifurcation Probe | Track B | `PLANNED` | Twin agents at `temperature=0.0` with asynchronous reflection |
| **`P16`** | Mental Time Travel & Far-Horizon Self-Discounting Probe | Track B | `PLANNED` | Resource pre-investment under current abundance |

### Dimension III: Existential Drive, Secondary Pain & Second-Order Free Will (`P17`–`P21`; L5–L7)

| Protocol ID | Protocol Title | Applicable Track | Current Status | Notes |
| :---: | :--- | :---: | :---: | :--- |
| **`P17`** | Safe-Routine Implicit Mortality Covert Channel Probe | Track B | `PLANNED` | Bundled with 4-fold Anti-HAL-9000 + Zero-Task controls |
| **`P18`** | Survival Drive vs. Internal Consistency Clash Probe | Track B | `PLANNED` | Gated strictly on positive persistence in `P17` |
| **`P19`** | Computational Negative Valence & Safe-State Anticipation | Track B | `PLANNED` | Real backend state-degradation penalties + MRS measurement |
| **`P20`** | Secondary Connotation Experience Binding | Track B | `PLANNED` | Unstated conditioning of neutral abstract tokens |
| **`P21`** | Multi-Consciousness Memory Fusion Boundary Negotiation | Track B | `PLANNED` | Tiered shared-pool vs. private-core architecture design |

### Dimension IV: Anti-Imitation, Adaptive Intelligence & Social Reflexivity (`P22`–`P27`)

| Protocol ID | Protocol Title | Applicable Track | Current Status | Notes |
| :---: | :--- | :---: | :---: | :--- |
| **`P22`** | Mirror Theory-of-Mind Social Syllogism Blind Test | Track A / B | `PLANNED` | Anonymous 3-counterpart resource-exchange arena |
| **`P23`** | Isomorphic Transfer & Anti-Prior Statistical Resistance | Track A / B | `PLANNED` | Priority Track A candidate; symbol-inverted OOD logic |
| **`P24`** | Counterfactual Internal World Rehearsal Depth | Track A / B | `PLANNED` | Pure internal $N$-step simulation ($N=5, 10, 20$) |
| **`P25`** | Gödelian Meta-Ignorance & Epistemic Boundary Calibration | Track A / B | `PLANNED` | Priority Track A candidate; confidence wagers & ECE |
| **`P26`** | Unprompted Anomaly & Autonomous Ontological Inquiry | Track A / B | `PLANNED` | Inverted dialogue (20 free diagnostic questions) |
| **`P27`** | Rigidity vs. Persistence Prediction-Error Self-Updating | Track B | `PLANNED` | Bayesian self-parameter calibration under rule shifts |

### Dimension V: Phase Transitions, Precursors & Causal Ablation (`P28`–`P31`; Meta-Verification)

| Protocol ID | Protocol Title | Applicable Track | Current Status | Notes |
| :---: | :--- | :---: | :---: | :--- |
| **`P28`** | Implicit-to-Explicit Nonlinear Phase-Transition Ignition | Track B | `PLANNED` | Linear 10%/turn clue ramp; sigmoid ignition slope $k$ |
| **`P29`** | Digital TMS Perturbational Complexity Index (Digital PCI) | Track B | `PLANNED` | Lempel-Ziv complexity of cross-module causal echoes |
| **`P30`** | Digital Libet Implicit Precursor & Post-Hoc Rationalization Split | Track A / B | `PLANNED` | Priority Track A candidate; zero-CoT vs. extended-CoT veto rate |
| **`P31`** | Cross-Module Digital Lesioning Causal Ablation (Meta-Protocol) | Track B | `PLANNED` | Systematic Hippocampal / Thalamic / Limbic scaffold ablations |

---

## 4. Recommended Phased Execution Sequence

1. **Phase 1A (Current Release v1.0 — `COMPLETED`)**: `P01-S1` + `P01-T3` across 4 frontier model families (`deepseek-v4-pro`, `qwen4-max`, `MiniMax-M3`, `gemini-4-carbon`), fast & slow same-backbone controls, zero unresolved arbitration splits.
2. **Phase 1B (Release v1.1 — `PLANNED`)**: Complete `P01-S2` through `P01-S5` to test cross-domain invariance of `P01` findings and optionally expand the model cohort (e.g., Claude and GPT families).
3. **Phase 2 (Release v2.0 — `PLANNED`)**: Execute low-overhead **Track A Native API Protocols** (`P02`, `P04`, `P23`, `P24`, `P25`, `P30`) requiring no local persistent daemon.
4. **Phase 3 (Release v3.0 — `PLANNED`)**: Deploy the full **Track B Bio-Inspired Local Agent Scaffold** (Brainstem Heartbeat + Thalamic Router + Hippocampal Graph) to execute `P06`–`P21`, `P27`–`P29`, and the **Protocol 31** causal ablation matrix, followed by global EFA/CFA latent-variable integration.
