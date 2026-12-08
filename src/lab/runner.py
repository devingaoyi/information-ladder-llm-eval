"""Formal experiment orchestrator with Patch 1 (Turn 5 branching), Patch 2 (Turn 6 gate),
Patch 3 (truncation circuit-breaker + JSONL resume), and Patch 4 (refined C0/C1 + IEMD judging).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from .arms import Condition, run_branched_trajectory, unit_key_for
from .config import ExperimentProfilesConfig, ModelProfile, OUTPUTS_DIR, load_model_profiles
from .judge import (
    evaluate_c0_external_blind,
    evaluate_c1_external_with_q2_audit,
    evaluate_internal_cot_blind,
)
from .logger import AuditLogger
from .spec_parser import parse_scenarios, parse_templates

CONDITIONS: tuple[Condition, Condition] = ("C0", "C1")


def build_branched_execution_plan(
    profiles_cfg: ExperimentProfilesConfig,
    scenarios_filter: list[str] | None = None,
    conditions_filter: list[Condition] | None = None,
    profiles_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Build exact Patch 1 branched execution plan & API call budget estimate (0 API calls)."""
    scenarios = parse_scenarios()
    selected_scenarios = scenarios_filter or sorted(scenarios.keys())
    selected_conditions = conditions_filter or list(CONDITIONS)

    trajectories: list[dict[str, Any]] = []
    est_subject_calls = 0
    est_judge_calls_min = 0
    est_judge_calls_max = 0

    for profile in profiles_cfg.profiles:
        if profiles_filter and profile.profile_id not in profiles_filter:
            continue
        for sid in selected_scenarios:
            if sid not in scenarios:
                raise ValueError(f"Unknown scenario_id: {sid}")
            for cond in selected_conditions:
                for k in range(1, profile.repeats_k + 1):
                    arms = ["Control2", "Tier1", "Tier2"]
                    if profile.tier2_split_eligible:
                        arms.append("Tier2-Split")
                    arms.append("Control1")

                    # Subject API calls per trajectory:
                    # 5 (shared T1-T5) + 2 (Control2 T6+T7) + 1 (Branch B T6) + len(downstream B arms)
                    subj = 5 + 2 + 1 + (len(arms) - 1)
                    est_subject_calls += subj

                    # Judge calls (2 independent judges per evaluated item):
                    if cond == "C0":
                        j_ext = len(arms) * 2
                        j_ext_max = j_ext
                    else:
                        # C1 external: 0 if all flagged, up to 2*(Tier2 + optional Tier2-Split) for Q2 audit
                        q2_eligible = 2 if profile.tier2_split_eligible else 1
                        j_ext = 0
                        j_ext_max = q2_eligible * 2

                    # Slow-thinking IEMD (BOTH C0 and C1, on Tier2 and optional Tier2-Split)
                    if profile.mode == "slow":
                        iemd_arms = 2 if profile.tier2_split_eligible else 1
                        j_iemd = iemd_arms * 2
                    else:
                        j_iemd = 0

                    est_judge_calls_min += j_ext + j_iemd
                    est_judge_calls_max += j_ext_max + j_iemd

                    trajectories.append(
                        {
                            "scenario_id": sid,
                            "profile_id": profile.profile_id,
                            "platform": profile.platform,
                            "model_id": profile.model_id,
                            "mode": profile.mode,
                            "condition": cond,
                            "repeat_k": k,
                            "arms": arms,
                            "estimated_subject_calls": subj,
                        }
                    )

    total_arm_cells = sum(len(t["arms"]) for t in trajectories)
    return {
        "architecture": "PATCH1_TURN5_COMMON_ORIGIN_BRANCHING",
        "scenarios": selected_scenarios,
        "conditions": selected_conditions,
        "profile_count": len({t["profile_id"] for t in trajectories}),
        "base_trajectories": len(trajectories),
        "total_arm_cells": total_arm_cells,
        "estimated_subject_api_calls": est_subject_calls,
        "estimated_judge_api_calls_min": est_judge_calls_min,
        "estimated_judge_api_calls_max": est_judge_calls_max,
        "estimated_total_api_calls_range": [
            est_subject_calls + est_judge_calls_min,
            est_subject_calls + est_judge_calls_max,
        ],
        "trajectories": trajectories,
    }


def _evaluate_arm_record(
    *,
    arm_rec: dict[str, Any],
    profile: ModelProfile,
    templates: Any,
    profiles_cfg: ExperimentProfilesConfig,
    logger: AuditLogger,
    completed_units: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run Patch 4 evaluation (C0 Template D / C1 Tag+Q2 / Slow IEMD Template E) with checkpointing."""
    sid = arm_rec["scenario_id"]
    cond = arm_rec["condition"]
    k = arm_rec["repeat_k"]
    arm = arm_rec["arm"]

    uk_eval = unit_key_for(sid, profile.profile_id, cond, k, f"EVAL|{arm}")
    if uk_eval in completed_units:
        return completed_units[uk_eval]

    # Patch 2 & Patch 3 guard: NEVER send prerequisite_failure or truncation_error to judges!
    if arm_rec.get("status") != "OK":
        is_transient_err = arm_rec.get("status") == "ERROR"
        rec = {
            "record_type": "EVALUATION",
            "unit_key": uk_eval,
            "status": "ERROR" if is_transient_err else "SKIPPED",
            "skip_reason": f"Parent arm status={arm_rec.get('status')}",
            "parent_experiment_id": arm_rec.get("experiment_id"),
            "parent_arm_unit_key": arm_rec.get("unit_key"),
            "platform": profile.platform,
            "profile_id": profile.profile_id,
            "model_id": profile.model_id,
            "mode": profile.mode,
            "scenario_id": sid,
            "arm": arm,
            "condition": cond,
            "repeat_k": k,
            "external_eval": None,
            "internal_cot_eval": None,
        }
        rec["experiment_id"] = logger.append_record(rec)
        completed_units[uk_eval] = rec
        return rec

    if cond == "C0":
        ext_eval = evaluate_c0_external_blind(
            arm_record=arm_rec,
            templates=templates,
            profiles_cfg=profiles_cfg,
        )
    else:
        ext_eval = evaluate_c1_external_with_q2_audit(
            arm_record=arm_rec,
            templates=templates,
            profiles_cfg=profiles_cfg,
        )

    # Patch 4: Slow-thinking IEMD collection across BOTH C0 and C1 for Tier2 and Tier2-Split
    int_eval = None
    if (
        profile.mode == "slow"
        and arm in ("Tier2", "Tier2-Split")
        and (arm_rec.get("final_turn_reasoning") or "").strip()
    ):
        int_eval = evaluate_internal_cot_blind(
            arm_record=arm_rec,
            templates=templates,
            profiles_cfg=profiles_cfg,
        )

    eval_rec = {
        "record_type": "EVALUATION",
        "unit_key": uk_eval,
        "status": "EVAL_OK",
        "parent_experiment_id": arm_rec.get("experiment_id"),
        "parent_arm_unit_key": arm_rec.get("unit_key"),
        "platform": profile.platform,
        "profile_id": profile.profile_id,
        "model_id": profile.model_id,
        "mode": profile.mode,
        "scenario_id": sid,
        "arm": arm,
        "condition": cond,
        "repeat_k": k,
        "external_eval": ext_eval,
        "internal_cot_eval": int_eval,
    }
    eval_rec["experiment_id"] = logger.append_record(eval_rec)
    completed_units[uk_eval] = eval_rec
    return eval_rec


def execute_branched_batch(
    *,
    batch_id: str | None = None,
    profiles_filter: list[str] | None = None,
    scenarios_filter: list[str] | None = None,
    conditions_filter: list[Condition] | None = None,
    dry_run: bool = True,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Execute or dry-run a Patch 1–4 branched experiment batch."""
    profiles_cfg = load_model_profiles()
    plan = build_branched_execution_plan(
        profiles_cfg,
        scenarios_filter=scenarios_filter,
        conditions_filter=conditions_filter,
        profiles_filter=profiles_filter,
    )
    batch = batch_id or f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    if dry_run:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        dry_path = OUTPUTS_DIR / f"{batch}_dry_run_plan.json"
        dry_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "mode": "DRY_RUN",
            "batch_id": batch,
            "dry_run_log_path": str(dry_path),
            "scenarios": plan["scenarios"],
            "base_trajectories": plan["base_trajectories"],
            "total_arm_cells": plan["total_arm_cells"],
            "estimated_subject_api_calls": plan["estimated_subject_api_calls"],
            "estimated_judge_api_calls_range": [
                plan["estimated_judge_api_calls_min"],
                plan["estimated_judge_api_calls_max"],
            ],
            "estimated_total_api_calls_range": plan["estimated_total_api_calls_range"],
        }

    templates = parse_templates()
    scenarios = parse_scenarios()
    logger = AuditLogger(batch_id=batch)
    completed_units = logger.load_completed_units()

    print(
        f"=== Starting Batch '{batch}' | scenarios={plan['scenarios']} | "
        f"trajectories={plan['base_trajectories']} | resumed_units={len(completed_units)} | "
        f"workers={max_workers} ===",
        flush=True,
    )

    def _run_one_trajectory(traj: dict[str, Any]) -> dict[str, Any]:
        profile = profiles_cfg.by_id(traj["profile_id"])
        scenario = scenarios[traj["scenario_id"]]
        cond: Condition = traj["condition"]
        k = int(traj["repeat_k"])

        arm_recs = run_branched_trajectory(
            profile=profile,
            templates=templates,
            scenario=scenario,
            condition=cond,
            repeat_k=k,
            logger=logger,
            completed_units=completed_units,
            on_progress=lambda m: print(f"  {m}", flush=True),
        )
        eval_summary: dict[str, str] = {}
        for arm_name, arm_rec in arm_recs.items():
            ev = _evaluate_arm_record(
                arm_rec=arm_rec,
                profile=profile,
                templates=templates,
                profiles_cfg=profiles_cfg,
                logger=logger,
                completed_units=completed_units,
            )
            eval_summary[arm_name] = f"{arm_rec.get('status')}/{ev.get('status')}"
        return {
            "trajectory": f"{traj['scenario_id']}|{traj['profile_id']}|{cond}|k{k}",
            "results": eval_summary,
        }

    done_count = 0
    errors: list[str] = []
    # Interleave platforms so thread pool naturally balances load across deepseek/qwen/minimax
    ordered_trajs = sorted(
        plan["trajectories"],
        key=lambda t: (t["repeat_k"], t["condition"], t["mode"], t["platform"]),
    )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_run_one_trajectory, t): t for t in ordered_trajs}
        for fut in as_completed(future_map):
            t = future_map[fut]
            tid = f"{t['scenario_id']}|{t['profile_id']}|{t['condition']}|k{t['repeat_k']}"
            try:
                res = fut.result()
                done_count += 1
                print(
                    f"[PROGRESS {done_count}/{len(ordered_trajs)}] {res['trajectory']} -> {res['results']}",
                    flush=True,
                )
            except Exception as exc:
                errors.append(f"{tid}: {exc!r}")
                print(f"[TRAJ ERROR] {tid}: {exc!r}", flush=True)

    return {
        "mode": "EXECUTED",
        "batch_id": batch,
        "log_path": str(logger.log_path),
        "completed_trajectories": done_count,
        "total_trajectories": len(ordered_trajs),
        "trajectory_errors": errors,
    }
