"""Offline coarse coordinate descent on bot.py planning weights (4 public + 16 mirrored maps)."""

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


def eval_cfg(scen_list: list[dict], overrides: dict) -> tuple[float, float, float, int]:
    scores, cr = [], 0
    for sc in scen_list:
        em = SimulationEngine(sc, record_replay=False)
        cfg = em.get_init_config()
        draft = bot.SkyFleetController(cfg).select_fleet(cfg)
        eng = SimulationEngine(sc, record_replay=False, fleet_draft=draft)
        ctrl = bot.SkyFleetController(eng.get_init_config())
        for k, v in overrides.items():
            setattr(ctrl, k, v)
        for _ in range(eng.max_ticks):
            eng.step(ctrl.decide(eng.get_observation()))
        s = eng.get_score()
        scores.append(s["total_score"])
        cr += s["stats"]["crashed_drones"] + s["stats"]["nfz_violations"] + s["stats"]["invalid_actions"]
    a = aggregate_round_scores(scores)
    return a["final_score"], a["avg_score"], a["min_score"], cr


def main() -> None:
    best = {
        "bat_weight": 0.25,
        "urg_boost_val": 0.40,
        "stay_bonus_val": 1.15,
        "heavy_fit": 2.10,
        "runner_fit": 1.55,
        "pad_queue_pen": 3.5,
    }
    best_pub = eval_cfg(PUB_SCEN, best)
    best_mir = eval_cfg(MIR_SCEN, best)
    print(f"Baseline: Pub F={best_pub[0]:.2f} A={best_pub[1]:.2f} M={best_pub[2]:.2f} Err={best_pub[3]} | 16M F={best_mir[0]:.2f} Err={best_mir[3]}", flush=True)

    grid = {
        "bat_weight": [0.10, 0.18, 0.25, 0.35, 0.50],
        "urg_boost_val": [0.15, 0.30, 0.40, 0.60, 0.80],
        "stay_bonus_val": [1.00, 1.10, 1.15, 1.25, 1.40],
        "heavy_fit": [1.50, 2.10, 2.60],
        "runner_fit": [1.20, 1.55, 1.90],
        "pad_queue_pen": [2.0, 3.5, 6.0, 10.0],
    }

    for key, vals in grid.items():
        for val in vals:
            if val == best[key]:
                continue
            cand = {**best, key: val}
            pf, pa, pm, perr = eval_cfg(PUB_SCEN, cand)
            if perr == 0 and pf > best_pub[0] + 0.25:
                mf, ma, mm, merr = eval_cfg(MIR_SCEN, cand)
                print(f"  Test {key}={val}: Pub F={pf:.2f} M={pm:.2f} | 16M F={mf:.2f} Err={merr}", flush=True)
                if merr == 0 and mf > best_mir[0] + 0.25:
                    best = cand
                    best_pub = (pf, pa, pm, perr)
                    best_mir = (mf, ma, mm, merr)
                    print(f"  >>> ACCEPTED {key}={val} -> Pub F={pf:.2f}, 16M F={mf:.2f}", flush=True)

    print(f"\nBest config: {best}")
    print(f"Best Pub: F={best_pub[0]:.2f} A={best_pub[1]:.2f} M={best_pub[2]:.2f} Err={best_pub[3]}")
    print(f"Best 16M: F={best_mir[0]:.2f} A={best_mir[1]:.2f} M={best_mir[2]:.2f} Err={best_mir[3]}")


if __name__ == "__main__":
    main()
