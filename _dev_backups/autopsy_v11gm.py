"""Deep Point-Leak Autopsy on v11_GM across 4 Public maps + priv_sim_06."""

from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

import bot
from skyfleet.engine import SimulationEngine
from skyfleet.helpers import HUB_DOCK_RADIUS, distance, intersects_storm
from skyfleet.scoring import PRIORITY_WEIGHTS, compute_order_freshness


def analyze_scenario(path: str) -> None:
    sc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    em = SimulationEngine(sc, record_replay=False)
    cfg = em.get_init_config()
    draft = bot.SkyFleetController(cfg).select_fleet(cfg)
    eng = SimulationEngine(sc, record_replay=False, fleet_draft=draft)
    ctrl = bot.SkyFleetController(eng.get_init_config())

    tick_cats = Counter()
    storm_moves = 0
    dock_arrival_bats: list[float] = []
    dock_arrival_pcts: list[float] = []
    chg_start_pcts: list[float] = []
    load_start_pcts: list[float] = []

    was_at_hub: dict[str, bool] = {}
    was_charging: dict[str, bool] = {}
    for d in eng.drones:
        at_h = any(distance(d["x"], d["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in eng.hubs)
        was_at_hub[d["id"]] = at_h
        was_charging[d["id"]] = False

    # Instrumentation for why 1-order LOADs didn't take a 2nd order
    single_load_reasons = Counter()
    load_by_class = Counter()
    ord_by_class = Counter()

    for t in range(eng.max_ticks):
        obs = eng.get_observation()
        pre_pos = {d["id"]: (d["x"], d["y"], bool(d["cargo"]), d["battery"], d["max_battery"], d["drone_class"], d["max_payload"]) for d in obs["drones"]}
        pre_storms = obs["storms"]
        acts = ctrl.decide(obs)
        act_map = {a["drone_id"]: a for a in acts}

        # Analyze every LOAD decision on this tick
        avail_by_hub: dict[str, list[dict]] = {}
        for o in obs["orders"]:
            if o["status"] == "AVAILABLE":
                avail_by_hub.setdefault(o["hub_id"], []).append(o)
        loaded_this_tick = {
            oid for a in acts if a["type"] == "LOAD" for oid in a.get("order_ids", [])
        }
        hub_map = {h["id"]: h for h in obs["hubs"]}
        active_nfzs = [z for z in obs["no_fly_zones"] if z.get("status") == "ACTIVE"]

        for a in acts:
            if a["type"] == "LOAD":
                did = a["drone_id"]
                oids = a.get("order_ids", [])
                _, _, _, bat, mbat, dclass, max_p = pre_pos[did]
                load_by_class[dclass] += 1
                ord_by_class[dclass] += len(oids)
                load_start_pcts.append(100.0 * bat / mbat)

                if len(oids) == 1 and dclass in ("RUNNER", "HEAVY"):
                    hid = a["hub_id"]
                    h = hub_map[hid]
                    d_obj = next(d for d in obs["drones"] if d["id"] == did)
                    o1 = next(o for o in obs["orders"] if o["id"] == oids[0])
                    others_all = [o for o in avail_by_hub.get(hid, []) if o["id"] != o1["id"]]
                    others_unclaimed = [o for o in others_all if o["id"] not in loaded_this_tick]
                    if not others_all:
                        single_load_reasons[f"{dclass}:0_no_other_avail_at_hub"] += 1
                    elif not others_unclaimed:
                        single_load_reasons[f"{dclass}:1_other_claimed_same_tick"] += 1
                    else:
                        rem_p = max_p - float(o1["weight"])
                        fit_w = [o for o in others_unclaimed if float(o["weight"]) <= rem_p - 1e-6]
                        if not fit_w:
                            single_load_reasons[f"{dclass}:2_all_exceed_rem_payload"] += 1
                        else:
                            # Test _evaluate_bundle on (o1, o2)
                            buf = ctrl._safety_buffer(d_obj, obs["wind"]["vx"], obs["wind"]["vy"])
                            storm_at = {o["id"]: False for o in obs["orders"]}
                            nfz_at = {o["id"]: False for o in obs["orders"]}
                            hdist = {(hid, o["id"]): distance(h["x"], h["y"], o["x"], o["y"]) for o in obs["orders"] if o["hub_id"] == hid}
                            rc, lc = {}, {}
                            r1 = ctrl._evaluate_bundle(
                                d_obj, h, (o1,), 0, 0.0, t, obs["hubs"],
                                obs["wind"]["vx"], obs["wind"]["vy"], pre_storms, active_nfzs, buf,
                                True, True, rc, lc, storm_at, nfz_at, hdist, {x["id"]: 0 for x in obs["hubs"]}, hid
                            )
                            best_r2 = None
                            any_feas_any_bat = False
                            any_feas_now = False
                            for o2 in fit_w:
                                r2 = ctrl._evaluate_bundle(
                                    d_obj, h, (o1, o2), 0, 0.0, t, obs["hubs"],
                                    obs["wind"]["vx"], obs["wind"]["vy"], pre_storms, active_nfzs, buf,
                                    True, True, rc, lc, storm_at, nfz_at, hdist, {x["id"]: 0 for x in obs["hubs"]}, hid
                                )
                                if r2 is not None:
                                    any_feas_any_bat = True
                                    if r2[1] == 0:
                                        any_feas_now = True
                                        if best_r2 is None or r2[0] > best_r2[0]:
                                            best_r2 = r2
                            if not any_feas_any_bat:
                                # Check if max_bat or expire_tick killed it
                                d_full = dict(d_obj, battery=d_obj["max_battery"])
                                feas_full = any(
                                    ctrl._evaluate_bundle(
                                        d_full, h, (o1, o2), 0, 0.0, t, obs["hubs"],
                                        obs["wind"]["vx"], obs["wind"]["vy"], pre_storms, active_nfzs, buf,
                                        True, True, {}, {}, storm_at, nfz_at, hdist, {x["id"]: 0 for x in obs["hubs"]}, hid
                                    ) is not None
                                    for o2 in fit_w
                                )
                                if not feas_full:
                                    single_load_reasons[f"{dclass}:3_1tank_max_bat_or_expire_infeasible"] += 1
                                else:
                                    single_load_reasons[f"{dclass}:4_infeasible_at_cur_bat"] += 1
                            elif not any_feas_now:
                                single_load_reasons[f"{dclass}:5_needs_extra_chg_ticks(chg_t>0)"] += 1
                            else:
                                ratio = best_r2[0] / max(1e-6, r1[0]) if r1 else 0.0
                                if min(distance(o2["x"], o2["y"], o1["x"], o1["y"]) for o2 in fit_w) > 420.0:
                                    single_load_reasons[f"{dclass}:6_dist_over_420_filter"] += 1
                                elif ratio < 0.72:
                                    single_load_reasons[f"{dclass}:7_rate_floor(<0.72, max_ratio={ratio:.2f})"] += 1
                                else:
                                    single_load_reasons[f"{dclass}:8_other(ratio={ratio:.2f})"] += 1

        eng.step(acts)

        for d in eng.drones:
            did = d["id"]
            st = d["status"]
            sx, sy, had_cargo, pre_bat, mbat, _, _ = pre_pos[did]
            act = act_map.get(did, {"type": "IDLE"})
            at_h_now = any(distance(d["x"], d["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS for h in eng.hubs)
            if at_h_now and not was_at_hub[did]:
                dock_arrival_bats.append(d["battery"])
                dock_arrival_pcts.append(100.0 * d["battery"] / mbat)
            was_at_hub[did] = at_h_now

            is_chg = st == "CHARGING"
            if is_chg and not was_charging[did]:
                chg_start_pcts.append(100.0 * pre_bat / mbat)
            was_charging[did] = is_chg

            if act["type"] == "MOVE":
                tick_cats["MOVE_L" if had_cargo else "MOVE_E"] += 1
                if intersects_storm(sx, sy, d["x"], d["y"], pre_storms):
                    storm_moves += 1
            elif st == "CHARGING":
                tick_cats["CHARGING"] += 1
            elif st in ("WAITING_PAD", "NO_POWER") or (act["type"] == "CHARGE" and st != "CHARGING"):
                tick_cats["WAITING_PAD"] += 1
            elif act["type"] in ("LOAD", "UNLOAD"):
                tick_cats["LOAD"] += 1
            elif act["type"] == "DELIVER":
                tick_cats["DELIVER"] += 1
            else:
                tick_cats["IDLE"] += 1

    sc_res = eng.get_score()
    tot_dt = sum(tick_cats.values())
    all_orders = eng._all_orders
    tot_w = sum(float(o["base_reward"]) * PRIORITY_WEIGHTS[o["priority"]] for o in all_orders)

    # Late deliveries analysis
    ontime = 0
    late = 0
    late_pts_lost = 0.0
    late_buckets = Counter()
    for o in all_orders:
        if o["status"] == "DELIVERED":
            dt = int(o["delivered_tick"])
            dl = int(o["deadline_tick"])
            if dt <= dl:
                ontime += 1
            else:
                late += 1
                diff = dt - dl
                b = "1-3t" if diff <= 3 else ("4-8t" if diff <= 8 else ">8t")
                late_buckets[f"{o['priority']}:{b}"] += 1
                pw = PRIORITY_WEIGHTS[o["priority"]]
                val = float(o["base_reward"]) * pw
                fr = compute_order_freshness(o, dt)
                # Lost 50% of 450 Val + 100% of 250 SLA = 475 * fr * val / tot_w
                late_pts_lost += (475.0 * fr * val) / max(1.0, tot_w)

    # Missed CRITICAL & URGENT
    missed_cu = Counter()
    missed_cu_pts = Counter()
    for o in all_orders:
        if o["status"] != "DELIVERED" and o["priority"] in ("CRITICAL", "URGENT"):
            w = float(o["weight"])
            wb = "<=4" if w <= 4.0 else ("4-7.5" if w <= 7.5 else ">7.5")
            st_why = "loaded_endgame" if o["first_loaded_tick"] is not None else ("unscanned" if o["spawn_tick"] is None else "never_loaded")
            key = f"{o['priority']}|{wb}|{st_why}"
            missed_cu[key] += 1
            val = float(o["base_reward"]) * PRIORITY_WEIGHTS[o["priority"]]
            missed_cu_pts[f"{o['priority']}|{wb}"] += (700.0 * val) / max(1.0, tot_w)

    print(f"=== {sc['id']} | Score={sc_res['total_score']:.2f} (Val={sc_res['components']['delivery_value']}, SLA={sc_res['components']['ontime_sla']}, Eff={sc_res['components']['energy_efficiency']}, Early={sc_res['components']['early_bonus']}) ===")
    pct_str = " | ".join(f"{k}={100.0*tick_cats[k]/max(1,tot_dt):.1f}%" for k in ("MOVE_L", "MOVE_E", "CHARGING", "WAITING_PAD", "IDLE", "LOAD", "DELIVER"))
    print(f"  1. Ticks ({tot_dt}): {pct_str}")
    ol_str = {c: f"{ord_by_class[c]}/{load_by_class[c]}={ord_by_class[c]/max(1,load_by_class[c]):.2f}" for c in ("SCOUT", "RUNNER", "HEAVY")}
    print(f"  2. ord/load: {ol_str}")
    top_reasons = ", ".join(f"{k}:{v}" for k, v in sorted(single_load_reasons.items()))
    print(f"     1-ord reasons (R/H): {top_reasons}")
    print(f"  3. On-Time={ontime} | Late={late} | Pts lost to Late={late_pts_lost:.1f} pts | {dict(late_buckets)}")
    cu_pts_tot = sum(missed_cu_pts.values())
    cu_str = ", ".join(f"{k}:{v} ({missed_cu_pts[k.rsplit('|',1)[0]]:.1f}pts)" for k, v in sorted(missed_cu.items()))
    print(f"  4. Missed CRIT/URG ({cu_pts_tot:.1f} pts potential): {cu_str}")
    avg_arr = sum(dock_arrival_pcts) / max(1, len(dock_arrival_pcts))
    avg_chg = sum(chg_start_pcts) / max(1, len(chg_start_pcts))
    avg_ld = sum(load_start_pcts) / max(1, len(load_start_pcts))
    print(f"  5. Bat% at hub arrival={avg_arr:.1f}% (n={len(dock_arrival_pcts)}) | at CHG start={avg_chg:.1f}% | at LOAD={avg_ld:.1f}% | Storm moves={storm_moves}\n")


if __name__ == "__main__":
    for p in sorted(glob.glob("scenarios/*.json")) + ["stress_scenarios/priv_sim_06_hub_spoke_relay.json"]:
        analyze_scenario(p)
