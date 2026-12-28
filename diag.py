"""Diagnostic script to profile SkyFleetController behavior across all 4 public scenarios."""

from __future__ import annotations

import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

from skyfleet.engine import SimulationEngine
from skyfleet.helpers import intersects_storm
from bot import SkyFleetController


def analyze_scenario(path: str) -> None:
    sc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    em = SimulationEngine(sc, record_replay=False)
    init_cfg = em.get_init_config()
    draft = SkyFleetController(init_cfg).select_fleet(init_cfg)
    eng = SimulationEngine(sc, record_replay=False, fleet_draft=draft)
    ctrl = SkyFleetController(eng.get_init_config())

    status_ticks: Counter[str] = Counter()
    move_empty = 0
    move_loaded = 0
    storm_moves = 0

    load_counts: dict[str, list[int]] = defaultdict(list)
    load_util: dict[str, list[float]] = defaultdict(list)

    for _ in range(eng.max_ticks):
        obs = eng.get_observation()
        acts = ctrl.decide(obs)
        act_by_d = {a["drone_id"]: a for a in acts}

        pre_pos = {d["id"]: (d["x"], d["y"], len(d["cargo"]), d["drone_class"], d["max_payload"]) for d in eng.drones}
        storms_now = list(eng.storms)

        eng.step(acts)

        for d in eng.drones:
            did = d["id"]
            st = d["status"]
            px, py, pre_cargo_len, dclass, max_p = pre_pos[did]
            if st == "MOVING":
                if pre_cargo_len > 0:
                    move_loaded += 1
                else:
                    move_empty += 1
                if intersects_storm(px, py, d["x"], d["y"], storms_now):
                    storm_moves += 1
            else:
                status_ticks[st] += 1

            act = act_by_d.get(did)
            if act and act["type"] == "LOAD" and st == "LOADING":
                n_ord = len(act["order_ids"])
                load_counts[dclass].append(n_ord)
                load_util[dclass].append(d["payload_weight"] / max_p * 100.0)

    total_dt = move_empty + move_loaded + sum(status_ticks.values())
    score = eng.get_score()
    st = score["stats"]
    fs = eng.fleet_summary

    missed_pri: Counter[str] = Counter()
    missed_w: Counter[str] = Counter()
    for o in eng._all_orders:
        if o["status"] != "DELIVERED":
            missed_pri[o["priority"]] += 1
            w = o["weight"]
            if w <= 4.0:
                missed_w["<=4"] += 1
            elif w <= 7.5:
                missed_w["4-7.5"] += 1
            else:
                missed_w[">7.5"] += 1

    print(f"\n=== {eng.scenario_id} (Score={score['total_score']:.2f}, Unused Budget=${fs['budget'] - fs['total_cost']}) ===")
    print(
        f"  Ticks (% of {total_dt}): "
        f"MOVE_LOADED={100*move_loaded/total_dt:.1f}%, "
        f"MOVE_EMPTY={100*move_empty/total_dt:.1f}%, "
        f"CHARGING={100*status_ticks['CHARGING']/total_dt:.1f}%, "
        f"WAIT_PAD={100*status_ticks['WAITING_PAD']/total_dt:.1f}%, "
        f"NO_PWR={100*status_ticks['NO_POWER']/total_dt:.1f}%, "
        f"DOCKED/IDLE={100*(status_ticks['DOCKED']+status_ticks['IDLE'])/total_dt:.1f}%, "
        f"LOAD/UNLD={100*(status_ticks['LOADING']+status_ticks['UNLOADING'])/total_dt:.1f}%, "
        f"DELIV={100*status_ticks['DELIVERING']/total_dt:.1f}%, "
        f"HOVER={100*status_ticks['HOVER']/total_dt:.1f}%"
    )
    batch_parts = []
    for cls in ("SCOUT", "RUNNER", "HEAVY"):
        cnts = load_counts[cls]
        utils = load_util[cls]
        if cnts:
            batch_parts.append(f"{cls}: {sum(cnts)/len(cnts):.2f} ord/load ({sum(utils)/len(utils):.1f}% cap, n={len(cnts)})")
        else:
            batch_parts.append(f"{cls}: 0 loads")
    print("  Batching: " + " | ".join(batch_parts))
    print(
        f"  Deliveries: {st['delivered_orders']}/{st['total_orders']} "
        f"(On-Time={st['ontime_orders']}, Late={st['late_orders']}) | Storm moves={storm_moves}"
    )
    print(
        f"  Missed ({st['total_orders'] - st['delivered_orders']}): "
        f"CRT={missed_pri['CRITICAL']}, URG={missed_pri['URGENT']}, STD={missed_pri['STANDARD']} | "
        f"<=4kg={missed_w['<=4']}, 4-7.5kg={missed_w['4-7.5']}, >7.5kg={missed_w['>7.5']}"
    )


if __name__ == "__main__":
    for p in sorted(glob.glob("scenarios/*.json")):
        analyze_scenario(p)
