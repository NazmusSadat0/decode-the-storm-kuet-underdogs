#!/usr/bin/env python3
"""Standalone unseen stress-test runner for Decode the Storm bots."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from skyfleet.engine import SimulationEngine
from skyfleet.scoring import aggregate_round_scores
from skyfleet.validator import validate_fleet_draft


def load_controller_class(bot_path: Path) -> tuple[type[Any], types.ModuleType]:
    source = bot_path.read_text(encoding="utf-8-sig", errors="replace")
    bot_mod = types.ModuleType("skyfleet_bot_qa")
    ns = bot_mod.__dict__
    ns["__name__"] = "skyfleet_bot_qa"
    ns["__file__"] = str(bot_path)
    prev = sys.modules.get("skyfleet_bot_qa")
    sys.modules["skyfleet_bot_qa"] = bot_mod
    try:
        exec(compile(source, str(bot_path), "exec"), ns)
    finally:
        if prev is None:
            sys.modules.pop("skyfleet_bot_qa", None)
        else:
            sys.modules["skyfleet_bot_qa"] = prev
    cls = ns.get("SkyFleetController")
    if cls is None or not callable(cls):
        raise AttributeError(f"Class 'SkyFleetController' not found in {bot_path}")
    return cls, bot_mod


def run_scenario(
    controller_cls: type[Any],
    bot_mod: types.ModuleType,
    scenario_path: Path,
) -> dict[str, Any]:
    scenario = json.loads(scenario_path.read_text(encoding="utf-8-sig"))
    meta_engine = SimulationEngine(scenario, record_replay=False)
    init_cfg = meta_engine.get_init_config()

    prev = sys.modules.get("skyfleet_bot_qa")
    sys.modules["skyfleet_bot_qa"] = bot_mod
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            draft_ctrl = controller_cls(init_cfg)
            raw_draft = None
            if hasattr(draft_ctrl, "select_fleet") and callable(draft_ctrl.select_fleet):
                raw_draft = draft_ctrl.select_fleet(meta_engine.get_init_config())

        validated_draft = None
        if raw_draft is not None:
            known_hub_ids = {h["id"] for h in meta_engine.hubs}
            norm_draft, draft_errors = validate_fleet_draft(
                raw_draft,
                fleet_budget=meta_engine.fleet_budget,
                max_fleet_size=meta_engine.max_fleet_size,
                known_hub_ids=known_hub_ids,
            )
            if draft_errors:
                raise ValueError("Invalid fleet draft: " + "; ".join(draft_errors))
            validated_draft = norm_draft

        engine = SimulationEngine(scenario, record_replay=False, fleet_draft=validated_draft)
        if validated_draft is not None:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                controller = controller_cls(engine.get_init_config())
        else:
            controller = draft_ctrl

        cpu_total_ms = 0.0
        waiting_pad_ticks = 0
        no_power_ticks = 0

        for _ in range(engine.max_ticks):
            obs = engine.get_observation()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                t0 = time.process_time()
                raw_actions = controller.decide(obs)
                cpu_total_ms += (time.process_time() - t0) * 1000.0
            engine.step(raw_actions)
            for d in engine.drones:
                if d["status"] == "WAITING_PAD":
                    waiting_pad_ticks += 1
                elif d["status"] == "NO_POWER":
                    no_power_ticks += 1
    finally:
        if prev is None:
            sys.modules.pop("skyfleet_bot_qa", None)
        else:
            sys.modules["skyfleet_bot_qa"] = prev

    score_data = engine.get_score()
    expired = sum(1 for o in engine._all_orders if o["status"] == "EXPIRED")
    failed = sum(1 for o in engine._all_orders if o["status"] == "FAILED")
    hidden_unscanned = sum(1 for o in engine._all_orders if o["status"] == "HIDDEN")
    heavy_orders = [o for o in engine._all_orders if o["weight"] > 7.5]
    heavy_deliv = sum(1 for o in heavy_orders if o["status"] == "DELIVERED")
    perish_deliv = [o for o in engine._all_orders if o["perishable"] and o["status"] == "DELIVERED"]
    avg_fresh = (
        sum(o["delivered_freshness"] for o in perish_deliv if o["delivered_freshness"] is not None)
        / max(1, len(perish_deliv))
    )
    return {
        "scenario_id": engine.scenario_id,
        "scenario_name": engine.scenario_name,
        "score": score_data,
        "cpu_total_ms": round(cpu_total_ms, 2),
        "fleet_summary": dict(engine.fleet_summary),
        "diag": {
            "expired": expired,
            "failed": failed,
            "hidden_unscanned": hidden_unscanned,
            "waiting_pad_ticks": waiting_pad_ticks,
            "no_power_ticks": no_power_ticks,
            "heavy_total": len(heavy_orders),
            "heavy_deliv": heavy_deliv,
            "perish_deliv": len(perish_deliv),
            "avg_fresh": round(avg_fresh, 3) if perish_deliv else None,
        },
    }


def diagnose_bottleneck(res: dict[str, Any]) -> str:
    sc = res["score"]
    c = sc["components"]
    st = sc["stats"]
    dg = res["diag"]
    notes: list[str] = []

    if st["crashed_drones"] > 0:
        notes.append(f"{st['crashed_drones']} crash(es) (fleet_safety={c['fleet_safety']:.1f}/125, {dg['failed']} cargo failed)")
    if st["nfz_violations"] > 0:
        notes.append(f"{st['nfz_violations']} NFZ violation(s)")
    if st["invalid_actions"] > 0:
        notes.append(f"{st['invalid_actions']} invalid action(s)")
    if st["recon_total"] > 0 and st["recon_scanned"] < st["recon_total"]:
        notes.append(f"{st['recon_total'] - st['recon_scanned']}/{st['recon_total']} recon zones missed ({dg['hidden_unscanned']} hidden orders never revealed)")
    if dg["expired"] > 0:
        notes.append(f"{dg['expired']}/{st['total_orders']} orders expired")
    if st["late_orders"] > 0:
        late_pct = 100.0 * st["late_orders"] / max(1, st["delivered_orders"])
        notes.append(f"{st['late_orders']} late deliveries ({late_pct:.0f}% of delivered), capping SLA at {c['ontime_sla']:.1f}/250")
    if dg["waiting_pad_ticks"] > 50:
        notes.append(f"heavy pad contention ({dg['waiting_pad_ticks']} drone-ticks WAITING_PAD)")
    if dg["no_power_ticks"] > 20:
        notes.append(f"blackout stalling ({dg['no_power_ticks']} drone-ticks NO_POWER)")
    if dg["heavy_total"] >= 50 and dg["heavy_deliv"] < dg["heavy_total"] * 0.65:
        notes.append(f"heavy-cargo bottleneck ({dg['heavy_deliv']}/{dg['heavy_total']} orders >7.5 kg delivered)")
    if dg["avg_fresh"] is not None and dg["avg_fresh"] < 0.78:
        notes.append(f"low perishable freshness (avg {dg['avg_fresh']:.2f})")
    if c["energy_efficiency"] < 90.0:
        notes.append(f"low energy efficiency ({c['energy_efficiency']:.1f}/175, eff_raw={st.get('efficiency_raw', 0.0):.2f})")

    if not notes:
        notes.append(
            f"value/SLA gap (val={c['delivery_value']:.1f}/450, sla={c['ontime_sla']:.1f}/250, eff={c['energy_efficiency']:.1f}/175)"
        )
    return "; ".join(notes)


def print_summary(results: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 127)
    print("STRESS SCENARIOS SUMMARY (1000 base + early bonus)")
    print("=" * 127)
    print(
        f"{'Scenario ID':<30} | {'Score':>7} | {'Val':>5} | {'SLA':>5} | {'Eff':>5} | {'Safe':>5} | {'Early':>6} | "
        f"{'Deliv':>7} | {'Rec':>3} | {'Cr':>2} | {'NFZ':>3} | {'Inv':>3} | {'CPU(ms)':>7} | {'Fleet':<12}"
    )
    print("-" * 127)
    scores: list[float] = []
    for res in results:
        sc = res["score"]
        c = sc["components"]
        st = sc["stats"]
        fs = res["fleet_summary"]
        scores.append(sc["total_score"])
        deliv_str = f"{st['delivered_orders']}/{st['total_orders']}"
        rec_str = f"{st['recon_scanned']}/{st['recon_total']}"
        early_str = f"+{c.get('early_bonus', 0.0):.1f}"
        fleet_str = f"{fs.get('SCOUT', 0)}/{fs.get('RUNNER', 0)}/{fs.get('HEAVY', 0)} ${fs.get('total_cost', 0)}"
        print(
            f"{res['scenario_id']:<30} | {sc['total_score']:>7.2f} | "
            f"{c['delivery_value']:>5.1f} | {c['ontime_sla']:>5.1f} | "
            f"{c['energy_efficiency']:>5.1f} | {c['fleet_safety']:>5.1f} | {early_str:>6} | "
            f"{deliv_str:>7} | {rec_str:>3} | {st['crashed_drones']:>2} | "
            f"{st['nfz_violations']:>3} | {st['invalid_actions']:>3} | "
            f"{res['cpu_total_ms']:>7.1f} | {fleet_str:<12}"
        )
    agg = aggregate_round_scores(scores)
    print("-" * 127)
    print(
        f"Aggregate (0.70 * Avg + 0.30 * Min): Final = {agg['final_score']:.2f} "
        f"(Avg = {agg['avg_score']:.2f}, Min = {agg['min_score']:.2f})"
    )

    worst_two = sorted(results, key=lambda r: r["score"]["total_score"])[:2]
    print("\nWORST 2 STRESS MAPS (FAILURE / BOTTLENECK NOTES)")
    print("-" * 127)
    for rank, res in enumerate(worst_two, start=1):
        sc = res["score"]
        print(
            f"  #{rank} {res['scenario_id']} (Score: {sc['total_score']:.2f}): "
            f"{diagnose_bottleneck(res)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bot against unseen stress scenarios.")
    parser.add_argument("--bot", default="bot.py", help="Path to bot file (default: bot.py)")
    parser.add_argument(
        "--scenarios-dir",
        default="stress_scenarios",
        help="Directory with stress JSON files (default: stress_scenarios)",
    )
    args = parser.parse_args()

    bot_path = Path(args.bot)
    if not bot_path.is_file():
        bot_path = ROOT_DIR / args.bot
    sdir = Path(args.scenarios_dir)
    if not sdir.is_dir():
        sdir = ROOT_DIR / args.scenarios_dir

    scenario_paths = sorted(sdir.glob("*.json"))
    if not scenario_paths:
        print(f"No JSON scenarios found in {sdir}", file=sys.stderr)
        return 1

    cls, bot_mod = load_controller_class(bot_path)
    results = [run_scenario(cls, bot_mod, sp) for sp in scenario_paths]
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
