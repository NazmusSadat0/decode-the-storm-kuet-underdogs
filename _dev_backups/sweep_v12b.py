"""Focused sweep on launch_margin / launch_margin_pct + synergistic upgrades on top of A2."""

from __future__ import annotations

import bench32


def main() -> None:
    bm = bench32._load_bot("bot.py")
    cfgs = [
        ("m_8.0", {"launch_margin": 8.0}),
        ("m_11.0", {"launch_margin": 11.0}),
        ("m_14.0", {"launch_margin": 14.0}),
        ("m_18.0", {"launch_margin": 18.0}),
        ("m_22.0", {"launch_margin": 22.0}),
        ("mpct_0.10", {"launch_margin_pct": 0.10}),
        ("mpct_0.14", {"launch_margin_pct": 0.14}),
        ("mpct_0.18", {"launch_margin_pct": 0.18}),
        ("m14_wf", {"launch_margin": 14.0, "use_wf_legs": True}),
        ("m14_dem0.12", {"launch_margin": 14.0, "end_hub_demand_w": 0.12}),
        ("m14_xchg2", {"launch_margin": 14.0, "extra_chg_batch_ticks": 2, "extra_chg_rate_floor": 0.72}),
        ("m14_2opt", {"launch_margin": 14.0, "use_2opt_swap": True}),
    ]
    for name, ov in cfgs:
        pa, ps, pcr, pnfz, pinv, pcpu, lc, oc = bench32.run_suite(bm, bench32.PUB_SCEN, ov, True)
        sa, ss, scr, snfz, sinv, scpu, _, _ = bench32.run_suite(bm, bench32.STRESS_SCEN, ov)
        ol = {c: round(oc[c] / max(1, lc[c]), 2) for c in ("SCOUT", "RUNNER", "HEAVY")}
        print(
            f"{name:14s} | PUB={pa['final_score']:6.2f} (Avg={pa['avg_score']:6.2f} Min={pa['min_score']:6.2f}) {[round(x,1) for x in ps]} "
            f"| STR={sa['final_score']:6.2f} (Avg={sa['avg_score']:6.2f} Min={sa['min_score']:6.2f}) "
            f"| Cr={pcr+scr} NFZ={pnfz+snfz} Inv={pinv+sinv} | ord/ld={ol}",
            flush=True,
        )


if __name__ == "__main__":
    main()
