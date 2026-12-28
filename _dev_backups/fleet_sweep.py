"""Wide general fleet-mix sweep across 4 public maps and 16 mirrored maps."""

from __future__ import annotations

import glob
import json
from pathlib import Path

from skyfleet.engine import SimulationEngine
from skyfleet.scoring import aggregate_round_scores
import qa_runner
import bot

PUB_SCEN = [json.loads(Path(p).read_text(encoding="utf-8-sig")) for p in sorted(glob.glob("scenarios/*.json"))]
MIR_SCEN = [qa_runner._mirror(s, mx, my) for s in PUB_SCEN for mx, my in ((False, False), (True, False), (False, True), (True, True))]


def build_general_draft(cfg: dict, heavy_min: int, runner_target_frac: float, max_drones_bias: bool) -> list[dict]:
    budget = int(cfg["fleet_budget"])
    max_size = int(cfg["max_fleet_size"])
    hubs = sorted(cfg["hubs"], key=lambda h: (-int(h["charge_pads"]), h["id"]))
    h = min(heavy_min, budget // 150) if budget >= 600 else 0
    rem = budget - h * 150
    if max_drones_bias:
        # Maximize total drone count (SCOUTs first), then upgrade leftover to RUNNERs up to runner_target_frac
        r = min(max_size - h, max(0, int(budget * runner_target_frac + 1e-6) // 110))
        while h * 150 + r * 110 > budget and r > 0:
            r -= 1
        s = min(max_size - h - r, (budget - h * 150 - r * 110) // 80)
        rem = budget - (h * 150 + r * 110 + s * 80)
        while rem >= 30 and s > 2:
            s -= 1
            r += 1
            rem -= 30
    else:
        r = min(max_size - h - 2, max(0, int(budget * runner_target_frac + 1e-6) // 110))
        while h * 150 + r * 110 > budget and r > 0:
            r -= 1
        s = min(max_size - h - r, (budget - h * 150 - r * 110) // 80)
    classes = ["HEAVY"] * h + ["RUNNER"] * r + ["SCOUT"] * s
    ha = {x["id"]: 0 for x in hubs}
    draft = []
    for c in classes:
        bh = min(hubs, key=lambda x: (ha[x["id"]] / max(1, int(x["charge_pads"])), -int(x["charge_pads"]), x["id"]))
        ha[bh["id"]] += 1
        draft.append({"drone_class": c, "home_hub": bh["id"]})
    return draft


def eval_policy(scen_list: list[dict], heavy_min: int, rf: float, upg: bool):
    scores, cr, fleets = [], 0, []
    for sc in scen_list:
        em = SimulationEngine(sc, record_replay=False)
        cfg = em.get_init_config()
        dr = build_general_draft(cfg, heavy_min, rf, upg)
        eng = SimulationEngine(sc, record_replay=False, fleet_draft=dr)
        ctrl = bot.SkyFleetController(eng.get_init_config())
        for _ in range(eng.max_ticks):
            eng.step(ctrl.decide(eng.get_observation()))
        res = eng.get_score()
        scores.append(res["total_score"])
        cr += res["stats"]["crashed_drones"] + res["stats"]["nfz_violations"] + res["stats"]["invalid_actions"]
        if len(scen_list) == 4:
            fs = eng.fleet_summary
            fleets.append(f"{fs['SCOUT']}/{fs['RUNNER']}/{fs['HEAVY']}(${fs['total_cost']})")
    a = aggregate_round_scores(scores)
    return a["final_score"], a["avg_score"], a["min_score"], cr, [round(x, 1) for x in scores], fleets


def main() -> None:
    results = []
    seen_fleets = set()
    for hmin in (1, 2):
        for rf in (0.0, 0.11, 0.22, 0.33, 0.44, 0.50, 0.55):
            for upg in (False, True):
                # Deduplicate identical fleet tuples across the 4 public maps
                f_sig = tuple(
                    tuple(
                        (d["drone_class"], d["home_hub"])
                        for d in build_general_draft(SimulationEngine(sc, record_replay=False).get_init_config(), hmin, rf, upg)
                    )
                    for sc in PUB_SCEN
                )
                if f_sig in seen_fleets:
                    continue
                seen_fleets.add(f_sig)
                pf, pa, pm, pcr, psc, pfl = eval_policy(PUB_SCEN, hmin, rf, upg)
                results.append((pf, pa, pm, pcr, hmin, rf, upg, psc, pfl))
                print(f"H={hmin} rf={rf:.2f} upg={str(upg):5s} | Pub F={pf:.2f} A={pa:.2f} M={pm:.2f} Err={pcr} {psc} | {pfl}", flush=True)

    results.sort(key=lambda x: (-x[0] if x[3] == 0 else -1e9))
    print("\n=== TOP 5 ZERO-ERROR POLICIES (evaluating 16-mirrored) ===", flush=True)
    for pf, pa, pm, pcr, hmin, rf, upg, psc, pfl in results[:5]:
        mf, ma, mm, mcr, _, _ = eval_policy(MIR_SCEN, hmin, rf, upg)
        print(f"H={hmin} rf={rf:.2f} upg={str(upg):5s} | Pub F={pf:.2f} A={pa:.2f} M={pm:.2f} | 16M F={mf:.2f} Err={mcr} | {pfl}", flush=True)


if __name__ == "__main__":
    main()
