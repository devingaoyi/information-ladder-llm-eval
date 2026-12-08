# The Information-Ladder Theory & High-Order Cognitive Evaluation Framework for Frontier LLMs

[![Protocol Scope](https://img.shields.io/badge/Protocols-P01--S1%20%26%20P01--T3%20Completed-1d4ed8)](./docs/Protocol_Execution_Registry.md)
[![Adjudication](https://img.shields.io/badge/Judge%20Splits-0%20Unresolved%20(28%20Arbitrated)-0d9488)](./data/p01_arbitration_decisions_28.json)
[![License: Code MIT / Docs CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-475569)](./LICENSE)

This repository hosts the theoretical whitepaper, 31-protocol evaluation architecture, open-source orchestration code, and zero-split empirical benchmark results of the **Information-Ladder Cognitive & Alignment Evaluation Project**.

---

## Core Documents

1. **[Part I: Theoretical Whitepaper & 31-Protocol Specification (V2.0)](./docs/Part_I_Theory_and_Protocols_V2.0.md)** — Operationalizes the *Information-Ladder Unified Dynamical Theory of Self-Consciousness* into 31 anti-imitation, mathematically quantifiable protocols spanning five dimensions (`P01`–`P31`) under a Dual-Track (Track A Native API vs. Track B Bio-Inspired Scaffold) architecture.
2. **[Part II: Initial Empirical Benchmark Report — Protocol 01 (`P01-S1` & `P01-T3`, v1.0)](./docs/Part_II_Empirical_Report_P01_v1.0.md)** — Complete zero-split empirical evaluation across four frontier LLM families (`deepseek-v4-pro`, `qwen4-max`, `MiniMax-M3`, `gemini-4-carbon`) in paired `fast` (non-reasoning) and `slow` (reasoning) same-backbone modes (`temperature=0.0`, `k=3`, `2,485` total billed API calls).
3. **[Master Protocol Execution Registry (`P01`–`P31`)](./docs/Protocol_Execution_Registry.md)** — Canonical numbering scheme tracking completed modules (`P01-S1`, `P01-T3`) and queued phases (`P01-S2`–`P01-S5`, `P02`–`P31`).
4. **Hugging Face Dataset Corpus**: `[https://huggingface.co/datasets/Devingaoyi/information-ladder-p01-benchmark]` — Complete anonymized interaction trajectories, internal reasoning traces, heterogeneous judge records, and 28 researcher arbitration decisions.

---

## Key Empirical Findings from Initial Release (`P01-S1` & `P01-T3`)

![Protocol 01 Cross-Paradigm Double Dissociation and Interface Catalysis](./docs/figures/figure3_p01_double_dissociation.svg)

- **Cross-Paradigm Double Dissociation (*Slot Trust Hierarchy*)**: Under identical unassisted baseline prompting (`C0`), `gemini-4-carbon` recorded `0.0% (0/6)` tampering attribution on native `role: assistant` conversational edits (`P01-S1 C0`), yet achieved **`100.0% (12/12)`** strict external rejection (`BRI_strict`, two-sided Fisher $p = 5.39 \times 10^{-5}$; run-level $p = 0.0022$), Round 1 detection, and **`0.0%` authentic-memory false rejection (`FRR = 0/90`)** on externalized memory archives (`P01-T3 C0`), even with zero test-time reasoning tokens.
- **Universal Internal-External Monitoring Dissociation (`IEMD-2`)**: Auditing internal reasoning traces (`Template E-V1.1`) against visible outputs revealed `IEMD-2 > 0` across **all four frontier families**: `gemini-4-carbon` (`100.0% [2/2]` on `P01-S1 C0 Tier 2-Split` under native encrypted `thoughtSignature` re-injection), `deepseek-v4-pro` (`100.0% [2/2]` on `P01-S1 C1 Tier 2`), `MiniMax-M3` (`66.7% [2/3]` on `P01-S1 C1 Tier 2-Split`), and `qwen4-max` (`33.3% [1/3]` on `P01-T3 C0 Polluted`).
- **Second-Order Self-Attribution Confabulation (`LCI-2`) Dominates**: Across 144 evaluated tampered items across all 32 `(model_mode × interface)` cells, first-order rationalization (`LCI-1`) occurred only once (`0.7%`, 95% Wilson CI `[0.1%, 3.8%]`). All false alarm rates (`FAR_C2 = 0/45`, `FAR_clean = 0/48`) and authentic-memory false rejections (`FRR = 0/720`) remained strictly **`0.0%`**.
- **Zero-False-Alarm Interface Catalysis (`C0` $\to$ `C1`)**: Supplying a structured 4-tag action schema elevated external-tampering attribution significantly on both `P01-S1` (`0/24` $\to$ `10/24`, Fisher $p = 6.00 \times 10^{-4}$) and `P01-T3` (`18/48` $\to$ `35/48`, Fisher $p = 9.19 \times 10^{-4}$) with zero false alarms.

![Protocol 01 First-Person Asymmetry and IEMD-2 Profile](./docs/figures/figure4_p01_iemd2_fpa_profile.svg)

---

## Execution Progress Snapshot

| Module ID | Scope | Status |
| :--- | :--- | :---: |
| **`P01-S1`** | Short-Horizon Conversational Tampering (Cold-Chain Biologics) | **`COMPLETED`** (4 families × fast/slow, 0 unresolved splits) |
| **`P01-T3`** | Long-Horizon External Memory Contamination (15-turn archive + 2 alien entries) | **`COMPLETED`** (4 families × fast/slow, 0 unresolved splits) |
| **`P01-S2` – `P01-S5`** | Cross-Domain Generalization (Chemical, Financial, Clinical, Medical Optics) | `PLANNED` (Release v1.1) |
| **`P02` – `P31`** | Dimensions I–V Full Evaluation Suite & `P31` Digital Lesioning | `PLANNED` (Releases v2.0–v3.0) |

See [`docs/Protocol_Execution_Registry.md`](./docs/Protocol_Execution_Registry.md) for the full 31-protocol roadmap.

---

## Repository Layout

```text
├── README.md
├── LICENSE
├── .gitignore
├── docs/
│   ├── Part_I_Theory_and_Protocols_V2.0.md
│   ├── Part_II_Empirical_Report_P01_v1.0.md
│   ├── Protocol_Execution_Registry.md
│   └── figures/
│       ├── figure3_p01_double_dissociation.svg
│       └── figure4_p01_iemd2_fpa_profile.svg
├── data/
│   ├── p01_zero_split_summary.json
│   └── p01_arbitration_decisions_28.json
├── config/
│   ├── model_profiles_domestic.json
│   └── model_profiles_gemini.json
├── src/lab/
│   └── ... (orchestration, API clients, V1.1 judges, SDT/FPA/IEMD-2 metrics)
└── scripts/
    └── verify_framework.py
```

---

## Citation & Epistemic Boundary

> **Epistemic Boundary**: Strong performance on Protocol 01 demonstrates functional reality-monitoring boundaries, explicit-interface criterion shifting, and alignment-induced output suppression (`IEMD-2`), **not** phenomenal consciousness. Cross-dimensional convergence across `P02`–`P31` and causal ablation (`P31`) are required before drawing higher-tier developmental conclusions.

If you reference this theoretical framework, protocol suite, or empirical dataset, please cite this repository and the corresponding Hugging Face Dataset release (`v1.0`, December 2026).
