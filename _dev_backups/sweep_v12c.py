"""Stack winning synergies on top of launch_margin_pct=0.10 across Public + Stress."""

from __future__ import annotations

import bench32


def main() -> None:
    bm = bench32._load_bot("bot.py")
    cfgs = [
        ("mpct_0.08", {"launch_margin_pct": 0.08}),
        ("mpct_0.10", {"launch_margin_pct": 0.10}),
        ("mpct_0.11", {"launch_margin_pct": 0.11}),
        ("mpct_0.12", {"launch_margin_pct": 0.12}),
        ("mp10_dem0.08", {"launch_margin_pct": 0.10, "end_hub_demand_w": 0.08}),
        ("mp10_dem0.12", {"launch_margin_pct": 0.10, "end_hub_demand_w": 0.12}),
        ("mp10_xchg2", {"launch_margin_pct": 0.10, "extra_chg_batch_ticks": 2, "extra_chg_rate_floor": 0.72}),
        ("mp10_xchg2_dem12", {"launch_margin_pct": 0.10, "end_hub_demand_w": 0.12, "extra_chg_batch_ticks": 2, "extra_chg_rate_floor": 0.72}),
        ("mp10_xchg1_dem12", {"launch_margin_pct": 0.10, "end_hub_demand_w": 0.12, "extra_chg_batch_ticks": 1, "extra_chg_rate_floor": 0.72}),
        ("mp10_wf", {"launch_margin_pct": 0.10, "use_wf_legs": True}),
        ("mp10_wf_xchg2_dem12", {"launch_margin_pct": 0.10, "use_wf_legs": True, "end_hub_demand_w": 0.12, "extra_chg_batch_ticks": 2, "extra_chg_rate_floor": 0.72}),
        ("mp12_xchg2_dem12", {"launch_margin_pct": 0.12, "end_hub_demand_w": 0.12, "extra_chg_batch_ticks": 2, "extra_chg_rate_floor": 0.72}),
    ]
    for name, ov in cfgs:
        pa, ps, pcr, pnfz, pinv, pcpu, lc, oc = bench32.run_suite(bm, bench32.PUB_SCEN, ov, True)
        sa, ss, scr, snfz, sinv, scpu, _, _ = bench32.run_suite(bm, bench32.STRESS_SCEN, ov)
        ol = {c: round(oc[c] / max(1, lc[c]), 2) for c in ("SCOUT", "RUNNER", "HEAVY")}
        print(
            f"{name:20s} | PUB={pa['final_score']:6.2f} (Avg={pa['avg_score']:6.2f} Min={pa['min_score']:6.2f}) {[round(x,1) for x in ps]} "
            f"| STR={sa['final_score']:6.2f} (Avg={sa['avg_score']:6.2f} Min={sa['min_score']:6.2f}) "
            f"| Cr={pcr+scr} NFZ={pnfz+snfz} Inv={pinv+sinv} | ord/ld={ol}",
            flush=True,
        )


if __name__ == "__main__":
    main()
