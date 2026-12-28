"""Local 4-public + 16-mirrored A/B test harness (not submitted)."""

from __future__ import annotations

import glob
import importlib.util
import json
import sys
from pathlib import Path

from skyfleet.engine import SimulationEngine
from skyfleet.scoring import aggregate_round_scores

SCEN = [json.loads(Path(p).read_text(encoding="utf-8-sig")) for p in sorted(glob.glob("scenarios/*.json"))]


def _mirror(sc: dict, mx: bool, my: bool) -> dict:
    out = json.loads(json.dumps(sc))
    out["id"] = sc["id"] + ("_mx" if mx else "") + ("_my" if my else "")
    for key in ("hubs", "orders", "hidden_orders", "no_fly_zones", "recon_zones", "storms"):
        for obj in out.get(key, []):
            if mx:
                obj["x"] = 1000.0 - float(obj["x"])
                if key == "storms" and "vx" in obj:
                    obj["vx"] = -float(obj["vx"])
            if my:
                obj["y"] = 1000.0 - float(obj["y"])
                if key == "storms" and "vy" in obj:
                    obj["vy"] = -float(obj["vy"])
    for w in out.get("wind_schedule", []):
        if mx:
            w["vx"] = -float(w["vx"])
        if my:
            w["vy"] = -float(w["vy"])
    return out


if "--robust" in sys.argv:
    SCEN = [_mirror(s, mx, my) for s in SCEN for mx, my in ((False, False), (True, False), (False, True), (True, True))]

_spec = importlib.util.spec_from_file_location("bot_ab", "bot.py")
bot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bot)


def run(overrides: dict) -> str:
    scores, cr, nfz, inv = [], 0, 0, 0
    for sc in SCEN:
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
        cr += s["stats"]["crashed_drones"]
        nfz += s["stats"]["nfz_violations"]
        inv += s["stats"]["invalid_actions"]
    a = aggregate_round_scores(scores)
    shown = [round(x, 1) for x in scores] if len(scores) <= 4 else []
    return f"{overrides} -> Final={a['final_score']:.2f} Avg={a['avg_score']:.2f} Min={a['min_score']:.2f} Cr={cr} NFZ={nfz} Inv={inv} | {shown}"


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "--robust"]
    configs = json.loads(args[0]) if args else [{}]
    for c in configs:
        print(run(c), flush=True)
