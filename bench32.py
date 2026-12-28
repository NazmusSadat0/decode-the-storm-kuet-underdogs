"""Local 32-map benchmark (4 Public + 16 Mirrored + 12 Stress) with ord/load & CPU stats."""

from __future__ import annotations

import glob
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from skyfleet.engine import SimulationEngine
from skyfleet.scoring import aggregate_round_scores


def _load_scenarios(pattern: str) -> list[dict]:
    return [json.loads(Path(p).read_text(encoding="utf-8-sig")) for p in sorted(glob.glob(pattern))]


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


PUB_SCEN = _load_scenarios("scenarios/*.json")
MIR_SCEN = [_mirror(s, mx, my) for s in PUB_SCEN for mx, my in ((False, False), (True, False), (False, True), (True, True))]
STRESS_SCEN = _load_scenarios("stress_scenarios/*.json")


def _load_bot(path: str = "bot.py"):
    spec = importlib.util.spec_from_file_location("bot_bench32", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_suite(bot_mod, scenarios: list[dict], overrides: dict, collect_loads: bool = False):
    scores = []
    cr = nfz = inv = 0
    max_cpu_ms = 0.0
    load_cnt = defaultdict(int)
    ord_cnt = defaultdict(int)
    for sc in scenarios:
        em = SimulationEngine(sc, record_replay=False)
        cfg = em.get_init_config()
        draft_ctrl = bot_mod.SkyFleetController(cfg)
        for k, v in overrides.items():
            if hasattr(draft_ctrl, k):
                setattr(draft_ctrl, k, v)
        draft = draft_ctrl.select_fleet(cfg)
        eng = SimulationEngine(sc, record_replay=False, fleet_draft=draft)
        init_cfg = eng.get_init_config()
        t0 = time.process_time()
        ctrl = bot_mod.SkyFleetController(init_cfg)
        for k, v in overrides.items():
            setattr(ctrl, k, v)
        dclass_map = {d["id"]: d["drone_class"] for d in init_cfg["drones"]}
        for _ in range(eng.max_ticks):
            obs = eng.get_observation()
            acts = ctrl.decide(obs)
            if collect_loads:
                for a in acts:
                    if a.get("type") == "LOAD" and a.get("order_ids"):
                        dc = dclass_map.get(a["drone_id"], "?")
                        load_cnt[dc] += 1
                        ord_cnt[dc] += len(a["order_ids"])
            eng.step(acts)
        cpu_ms = (time.process_time() - t0) * 1000.0
        if cpu_ms > max_cpu_ms:
            max_cpu_ms = cpu_ms
        s = eng.get_score()
        scores.append(s["total_score"])
        cr += s["stats"]["crashed_drones"]
        nfz += s["stats"]["nfz_violations"]
        inv += s["stats"]["invalid_actions"]
    agg = aggregate_round_scores(scores)
    return agg, scores, cr, nfz, inv, max_cpu_ms, load_cnt, ord_cnt


def main() -> None:
    bot_mod = _load_bot("bot.py")
    fast_mode = "--fast" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--fast"]
    configs = json.loads(args[0]) if args else [{}]
    for ov in configs:
        p_agg, p_sc, p_cr, p_nfz, p_inv, p_cpu, lc, oc = run_suite(bot_mod, PUB_SCEN, ov, collect_loads=True)
        ol = {c: round(oc[c] / max(1, lc[c]), 2) for c in ("SCOUT", "RUNNER", "HEAVY")}
        if fast_mode:
            s_agg, s_sc, s_cr, s_nfz, s_inv, s_cpu, _, _ = run_suite(bot_mod, STRESS_SCEN, ov)
            print(
                f"{ov}\n"
                f"  PUB: Final={p_agg['final_score']:.2f} Avg={p_agg['avg_score']:.2f} Min={p_agg['min_score']:.2f} "
                f"Cr={p_cr} NFZ={p_nfz} Inv={p_inv} maxCPU={p_cpu:.0f}ms {[round(x,1) for x in p_sc]}\n"
                f"  STR: Final={s_agg['final_score']:.2f} Avg={s_agg['avg_score']:.2f} Min={s_agg['min_score']:.2f} "
                f"Cr={s_cr} NFZ={s_nfz} Inv={s_inv} maxCPU={s_cpu:.0f}ms | ord/load={ol}",
                flush=True,
            )
        else:
            m_agg, _, m_cr, m_nfz, m_inv, m_cpu, _, _ = run_suite(bot_mod, MIR_SCEN, ov)
            s_agg, s_sc, s_cr, s_nfz, s_inv, s_cpu, _, _ = run_suite(bot_mod, STRESS_SCEN, ov)
            tot_cr = p_cr + m_cr + s_cr
            tot_nfz = p_nfz + m_nfz + s_nfz
            tot_inv = p_inv + m_inv + s_inv
            print(
                f"{ov}\n"
                f"  PUB: Final={p_agg['final_score']:.2f} Avg={p_agg['avg_score']:.2f} Min={p_agg['min_score']:.2f} maxCPU={p_cpu:.0f}ms {[round(x,1) for x in p_sc]}\n"
                f"  MIR: Final={m_agg['final_score']:.2f} Avg={m_agg['avg_score']:.2f} Min={m_agg['min_score']:.2f} maxCPU={m_cpu:.0f}ms\n"
                f"  STR: Final={s_agg['final_score']:.2f} Avg={s_agg['avg_score']:.2f} Min={s_agg['min_score']:.2f} maxCPU={s_cpu:.0f}ms\n"
                f"  32-MAP SAFETY: Cr={tot_cr} NFZ={tot_nfz} Inv={tot_inv} | ord/load={ol}",
                flush=True,
            )


if __name__ == "__main__":
    main()
