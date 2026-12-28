#!/usr/bin/env python3
"""Forensic crash & pad-contention tracer for a bot on a single scenario."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from skyfleet.engine import SimulationEngine
from skyfleet.helpers import (
    DIST_DRAIN_COEFF,
    HOVER_DRAIN,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    distance,
    in_nfz,
    in_storm,
    intersects_storm,
    segment_intersects_circle,
)
from skyfleet.validator import MAP_SIZE, validate_fleet_draft


def load_controller_class(bot_path: Path) -> tuple[type[Any], types.ModuleType]:
    source = bot_path.read_text(encoding="utf-8-sig", errors="replace")
    bot_mod = types.ModuleType("skyfleet_bot_trace")
    ns = bot_mod.__dict__
    ns["__name__"] = "skyfleet_bot_trace"
    ns["__file__"] = str(bot_path)
    prev = sys.modules.get("skyfleet_bot_trace")
    sys.modules["skyfleet_bot_trace"] = bot_mod
    try:
        exec(compile(source, str(bot_path), "exec"), ns)
    finally:
        if prev is None:
            sys.modules.pop("skyfleet_bot_trace", None)
        else:
            sys.modules["skyfleet_bot_trace"] = prev
    return ns["SkyFleetController"], bot_mod


def nearest_powered_hub(
    x: float, y: float, hubs: list[dict[str, Any]]
) -> tuple[str | None, float]:
    powered = [h for h in hubs if h.get("power_status") != "OUTAGE"]
    if not powered:
        return None, float("inf")
    h = min(powered, key=lambda hh: distance(x, y, hh["x"], hh["y"]))
    return h["id"], distance(x, y, h["x"], h["y"])


def compute_exact_drain_reason(
    drone_pre: dict[str, Any],
    act: dict[str, Any] | None,
    wind: dict[str, float],
    storms: list[dict[str, Any]],
    active_nfzs: list[dict[str, Any]],
    hubs: list[dict[str, Any]],
    engine: SimulationEngine,
) -> tuple[str, float, str]:
    """Replicate engine step drain math to report exact hazard flags and crash reason."""
    sx, sy = drone_pre["x"], drone_pre["y"]
    bat = drone_pre["battery"]
    if act is None or act.get("type") == "IDLE":
        st_hit = in_storm(sx, sy, storms)
        nfz_hit = in_nfz(sx, sy, active_nfzs)
        at_hub = any(distance(sx, sy, h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in hubs)
        if at_hub:
            return f"storm={st_hit},nfz={nfz_hit}", 0.0, "docked_idle"
        drain = HOVER_DRAIN * (STORM_BATTERY_MULT if st_hit else 1.0) + (NFZ_EXTRA_DRAIN if nfz_hit else 0.0)
        return (
            f"storm={st_hit},nfz={nfz_hit}",
            drain,
            f"HOVER drain={drain:.2f} > bat={bat:.2f}" + (" (storm x2.4)" if st_hit else "") + (" (+NFZ)" if nfz_hit else ""),
        )

    atype = act["type"]
    if atype == "MOVE":
        tx, ty = float(act["x"]), float(act["y"])
        st_start = in_storm(sx, sy, storms)
        nfz_start = in_nfz(sx, sy, active_nfzs)
        eff_speed = (
            drone_pre["max_speed"]
            * (STORM_SPEED_MULT if st_start else 1.0)
            * (NFZ_SPEED_MULT if nfz_start else 1.0)
        )
        dx, dy = tx - sx, ty - sy
        d_tgt = math.hypot(dx, dy)
        if d_tgt > 1e-6:
            step_len = min(d_tgt, eff_speed)
            mdx = (dx / d_tgt) * step_len + WIND_DRIFT_FACTOR * wind["vx"]
            mdy = (dy / d_tgt) * step_len + WIND_DRIFT_FACTOR * wind["vy"]
        else:
            mdx = WIND_DRIFT_FACTOR * wind["vx"]
            mdy = WIND_DRIFT_FACTOR * wind["vy"]
        nx = max(0.0, min(MAP_SIZE, sx + mdx))
        ny = max(0.0, min(MAP_SIZE, sy + mdy))
        actual_dist = math.hypot(nx - sx, ny - sy)
        st_hit = intersects_storm(sx, sy, nx, ny, storms)
        nfz_hit = any(
            segment_intersects_circle(sx, sy, nx, ny, z["x"], z["y"], z["radius"])
            for z in active_nfzs
        )
        base = (
            engine._drone_map[drone_pre["id"]]["base_drain"]
            + DIST_DRAIN_COEFF * actual_dist
            + WEIGHT_DRAIN_COEFF * drone_pre["payload_weight"]
        )
        mult = STORM_BATTERY_MULT if st_hit else 1.0
        drain = base * mult + (NFZ_EXTRA_DRAIN if nfz_hit else 0.0)
        parts = [f"base={base:.2f}", f"dist={actual_dist:.1f}", f"payload={drone_pre['payload_weight']:.1f}kg"]
        if st_hit:
            parts.append(f"STORM x{STORM_BATTERY_MULT}")
        if nfz_hit:
            parts.append(f"NFZ +{NFZ_EXTRA_DRAIN}")
        return (
            f"storm={st_hit},nfz={nfz_hit}",
            drain,
            f"MOVE drain={drain:.2f} > bat={bat:.2f} ({', '.join(parts)})",
        )

    if atype == "DELIVER":
        at_hub = any(distance(sx, sy, h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in hubs)
        st_hit = in_storm(sx, sy, storms)
        nfz_hit = in_nfz(sx, sy, active_nfzs)
        if at_hub:
            return f"storm={st_hit},nfz={nfz_hit}", 0.0, "deliver_at_hub"
        drain = 0.3 * (STORM_BATTERY_MULT if st_hit else 1.0) + (NFZ_EXTRA_DRAIN if nfz_hit else 0.0)
        return (
            f"storm={st_hit},nfz={nfz_hit}",
            drain,
            f"DELIVER drain={drain:.2f} > bat={bat:.2f}" + (" (STORM)" if st_hit else "") + (" (+NFZ)" if nfz_hit else ""),
        )

    st_hit = in_storm(sx, sy, storms)
    nfz_hit = in_nfz(sx, sy, active_nfzs)
    return f"storm={st_hit},nfz={nfz_hit}", 0.0, f"{atype} (no drain expected)"


def fmt_action(act: dict[str, Any] | None) -> str:
    if act is None:
        return "NONE"
    t = act.get("type", "?")
    lbl = act.get("debug_label") or ""
    if t == "MOVE":
        return f"MOVE({act['x']:.1f},{act['y']:.1f}) [{lbl}]"
    if t in ("CHARGE", "LOAD", "UNLOAD"):
        extra = ""
        if "order_ids" in act:
            extra = f" o={act['order_ids']}"
        return f"{t}({act.get('hub_id')}{extra}) [{lbl}]"
    if t == "DELIVER":
        return f"DELIVER({act.get('order_id')}) [{lbl}]"
    return f"{t} [{lbl}]"


def group_windows(tick_counts: dict[int, int]) -> list[tuple[int, int, int, int]]:
    """Group ticks into contiguous ranges: (start, end, total_drone_ticks, peak_queued)."""
    if not tick_counts:
        return []
    ticks = sorted(tick_counts.keys())
    windows: list[tuple[int, int, int, int]] = []
    st = prev = ticks[0]
    tot = tick_counts[st]
    peak = tick_counts[st]
    for t in ticks[1:]:
        if t == prev + 1:
            tot += tick_counts[t]
            peak = max(peak, tick_counts[t])
            prev = t
        else:
            windows.append((st, prev, tot, peak))
            st = prev = t
            tot = peak = tick_counts[t]
    windows.append((st, prev, tot, peak))
    return windows


def main() -> int:
    bot_path = ROOT_DIR / "bot.py"
    scenario_path = ROOT_DIR / "stress_scenarios" / "priv_sim_06_hub_spoke_relay.json"
    scenario = json.loads(scenario_path.read_text(encoding="utf-8-sig"))

    cls, bot_mod = load_controller_class(bot_path)
    meta_engine = SimulationEngine(scenario, record_replay=False)
    prev = sys.modules.get("skyfleet_bot_trace")
    sys.modules["skyfleet_bot_trace"] = bot_mod
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            draft_ctrl = cls(meta_engine.get_init_config())
            raw_draft = draft_ctrl.select_fleet(meta_engine.get_init_config()) if hasattr(draft_ctrl, "select_fleet") else None

        validated_draft = None
        if raw_draft is not None:
            norm_draft, errs = validate_fleet_draft(
                raw_draft,
                fleet_budget=meta_engine.fleet_budget,
                max_fleet_size=meta_engine.max_fleet_size,
                known_hub_ids={h["id"] for h in meta_engine.hubs},
            )
            if errs:
                raise ValueError("; ".join(errs))
            validated_draft = norm_draft

        engine = SimulationEngine(scenario, record_replay=False, fleet_draft=validated_draft)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            controller = cls(engine.get_init_config()) if validated_draft is not None else draft_ctrl

        history: dict[str, list[dict[str, Any]]] = defaultdict(list)
        crash_info: dict[str, dict[str, Any]] = {}
        wait_by_hub_tick: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        wait_drones_by_hub_tick: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))

        for _ in range(engine.max_ticks):
            tick = engine.tick
            obs = engine.get_observation()
            active_nfzs = engine._active_nfzs()
            storms_pre = [dict(s) for s in engine.storms]
            wind_pre = dict(obs["wind"])
            hubs_obs = obs["hubs"]
            drones_pre = {d["id"]: dict(d) for d in obs["drones"]}

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                raw_actions = controller.decide(obs)
            act_map = {a["drone_id"]: a for a in raw_actions if isinstance(a, dict) and "drone_id" in a}

            engine.step(raw_actions)

            for d_after in engine.drones:
                did = d_after["id"]
                if did in crash_info:
                    continue
                dp = drones_pre[did]
                act = act_map.get(did)
                ph_id, ph_dist = nearest_powered_hub(dp["x"], dp["y"], hubs_obs)
                haz, drain, reason = compute_exact_drain_reason(
                    dp, act, wind_pre, storms_pre, active_nfzs, hubs_obs, engine
                )
                rec = {
                    "tick": tick,
                    "drone_id": did,
                    "cls": dp["drone_class"],
                    "x": dp["x"],
                    "y": dp["y"],
                    "bat": dp["battery"],
                    "max_bat": dp["max_battery"],
                    "payload": dp["payload_weight"],
                    "action": fmt_action(act),
                    "wind": f"({wind_pre['vx']:+.1f},{wind_pre['vy']:+.1f})",
                    "haz": haz,
                    "nearest_hub": f"{ph_id}:{ph_dist:.1f}" if ph_id else "NONE:inf",
                    "status_after": d_after["status"],
                    "bat_after": d_after["battery"],
                    "drain": drain,
                    "reason": reason,
                }
                history[did].append(rec)
                if d_after["crashed"] and did not in crash_info:
                    crash_info[did] = rec

                if d_after["status"] == "WAITING_PAD":
                    hid = act.get("hub_id") if act and act.get("type") == "CHARGE" else "?"
                    wait_by_hub_tick[hid][tick] += 1
                    wait_drones_by_hub_tick[hid][tick].append(did)
    finally:
        if prev is None:
            sys.modules.pop("skyfleet_bot_trace", None)
        else:
            sys.modules["skyfleet_bot_trace"] = prev

    print("=" * 120)
    print(f"CRASH FORENSICS: {scenario['id']} | Fleet={engine.fleet_summary}")
    print(f"Hubs: {[(h['id'], h['x'], h['y'], 'pads=' + str(h['charge_pads'])) for h in engine.hubs]}")
    print(f"Blackouts: {scenario['hub_blackouts']}")
    print("=" * 120)

    if not crash_info:
        print("No drones crashed.")
    for did, ci in sorted(crash_info.items(), key=lambda kv: kv[1]["tick"]):
        print(f"\n--- CRASHED DRONE: {did} ({ci['cls']}) at tick {ci['tick']} ---")
        print(f"EXACT CRASH REASON: {ci['reason']}")
        print(f"{'Tick':>4} | {'Pos(x,y)':>13} | {'Bat':>6} | {'Pay':>4} | {'Wind':>13} | {'Storm/NFZ':>21} | {'NearPwrHub':>11} | {'PostStat':>11} | Action")
        print("-" * 120)
        tail = history[did][-10:]
        for r in tail:
            pos = f"({r['x']:.1f},{r['y']:.1f})"
            print(
                f"{r['tick']:>4} | {pos:>13} | {r['bat']:>6.1f} | {r['payload']:>4.1f} | "
                f"{r['wind']:>13} | {r['haz']:>21} | {r['nearest_hub']:>11} | {r['status_after']:>11} | {r['action']}"
            )

    total_wait = sum(sum(tc.values()) for tc in wait_by_hub_tick.values())
    print("\n" + "=" * 120)
    print(f"WAITING_PAD BREAKDOWN (Total = {total_wait} drone-ticks)")
    print("=" * 120)
    for hid in sorted(wait_by_hub_tick.keys()):
        hub_tot = sum(wait_by_hub_tick[hid].values())
        hub_obj = next((h for h in engine.hubs if h["id"] == hid), None)
        pads = hub_obj["charge_pads"] if hub_obj else "?"
        print(f"\nHub {hid} (charge_pads={pads}): {hub_tot} drone-ticks WAITING_PAD")
        windows = group_windows(wait_by_hub_tick[hid])
        print(f"  {'Tick Window':>13} | {'Ticks':>5} | {'Drone-Ticks':>11} | {'Peak Queue':>10} | {'Avg Queue':>9}")
        print("  " + "-" * 60)
        for st, en, dtot, peak in windows:
            span = en - st + 1
            print(f"  {f'{st}..{en}':>13} | {span:>5} | {dtot:>11} | {peak:>10} | {dtot/span:>9.2f}")
        # Also show peak tick detail
        peak_tick = max(wait_by_hub_tick[hid].items(), key=lambda kv: (kv[1], -kv[0]))[0]
        print(f"  Peak congestion tick: t={peak_tick} ({wait_by_hub_tick[hid][peak_tick]} queued: {wait_drones_by_hub_tick[hid][peak_tick]})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
