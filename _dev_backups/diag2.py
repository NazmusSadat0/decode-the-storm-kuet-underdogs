"""Temporary root-cause diagnostic: idle reasons + late-delivery lateness (not part of submission)."""

from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

from skyfleet.engine import SimulationEngine
from skyfleet.helpers import HUB_DOCK_RADIUS, distance
from bot import SkyFleetController


def run(path: str, idle_detail: bool) -> None:
    sc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    em = SimulationEngine(sc, record_replay=False)
    cfg = em.get_init_config()
    eng = SimulationEngine(sc, record_replay=False, fleet_draft=SkyFleetController(cfg).select_fleet(cfg))
    ctrl = SkyFleetController(eng.get_init_config())
    idle = Counter()
    for _ in range(eng.max_ticks):
        obs = eng.get_observation()
        acts = ctrl.decide(obs)
        if idle_detail:
            amap = {a["drone_id"]: a for a in acts}
            hubs = {h["id"]: h for h in obs["hubs"]}
            avail = [o for o in obs["orders"] if o["status"] == "AVAILABLE"]
            for d in obs["drones"]:
                a = amap.get(d["id"])
                if d["crashed"] or a is None or a["type"] != "IDLE":
                    continue
                hub = next((h for h in obs["hubs"] if distance(d["x"], d["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS), None)
                if hub is None:
                    reason = "airborne_idle"
                elif hub["power_status"] == "OUTAGE":
                    reason = "hub_outage_no_charge"
                else:
                    local = [o for o in avail if o["hub_id"] == hub["id"]]
                    fit = [o for o in local if o["weight"] <= d["max_payload"]]
                    if not local:
                        other = [o for o in avail if o["weight"] <= d["max_payload"]]
                        reason = "no_local_orders(other_hubs_have_fit)" if other else "no_orders_anywhere_fit"
                    elif not fit:
                        reason = "local_orders_too_heavy"
                    elif d["battery"] >= d["max_battery"] - 1e-6:
                        reason = "full_bat_local_fit_but_unassigned(claimed/infeasible)"
                    else:
                        reason = "other"
                idle[(d["drone_class"], reason)] += 1
        eng.step(acts)

    late = Counter()
    for o in eng._all_orders:
        if o["status"] == "DELIVERED" and o["delivered_tick"] > o["deadline_tick"]:
            by = o["delivered_tick"] - o["deadline_tick"]
            bucket = "1-5" if by <= 5 else ("6-15" if by <= 15 else ">15")
            late[(o["priority"], bucket)] += 1
    print(f"\n=== {eng.scenario_id} score={eng.get_score()['total_score']:.2f} ===")
    if idle_detail:
        print("  IDLE action breakdown (class, reason): ticks")
        for k, v in idle.most_common():
            print(f"    {k}: {v}")
    print("  Late deliveries (priority, ticks-late): " + ", ".join(f"{k[0][:3]} {k[1]}={v}" for k, v in sorted(late.items())))


if __name__ == "__main__":
    for p in sorted(glob.glob("scenarios/*.json")):
        run(p, idle_detail="pub_04" in p)
