"""Clean single-feature A/B sweep for v12_CARBON upgrades across Public + Stress."""

from __future__ import annotations

import bench32


def main() -> None:
    bm = bench32._load_bot("bot.py")
    cfgs = [
        ("0_baseline_v11GM", {}),
        ("A1_launch_margin_4.5", {"launch_margin": 4.5}),
        ("A2_launch_margin_8.0", {"launch_margin": 8.0}),
        ("A3_wf_legs_and_margin4.5", {"use_wf_legs": True, "launch_margin": 4.5}),
        ("B1_soft_reserve", {"use_soft_reserve": True}),
        ("B2_end_hub_demand_0.12", {"end_hub_demand_w": 0.12}),
        ("C1_extra_chg_batch_2", {"extra_chg_batch_ticks": 2, "extra_chg_rate_floor": 0.72}),
        ("C2_trip_fixed_ticks_6", {"trip_fixed_ticks": 6.0}),
        ("C3_trip_fixed_ticks_10", {"trip_fixed_ticks": 10.0}),
        ("D1_2opt_augment_swap", {"use_2opt_swap": True}),
        ("E1_late_mult_150", {"late_score_mult": 150.0}),
        ("E2_storm_goal_2.2", {"storm_goal_mult": 2.2}),
    ]
    for name, ov in cfgs:
        pa, ps, pcr, pnfz, pinv, pcpu, lc, oc = bench32.run_suite(bm, bench32.PUB_SCEN, ov, True)
        sa, ss, scr, snfz, sinv, scpu, _, _ = bench32.run_suite(bm, bench32.STRESS_SCEN, ov)
        ol = {c: round(oc[c] / max(1, lc[c]), 2) for c in ("SCOUT", "RUNNER", "HEAVY")}
        print(
            f"{name:26s} | PUB={pa['final_score']:6.2f} (Avg={pa['avg_score']:6.2f} Min={pa['min_score']:6.2f}) {[round(x,1) for x in ps]} "
            f"| STR={sa['final_score']:6.2f} (Avg={sa['avg_score']:6.2f} Min={sa['min_score']:6.2f}) "
            f"| Cr={pcr+scr} NFZ={pnfz+snfz} Inv={pinv+sinv} CPU={max(pcpu,scpu):.0f}ms | ord/ld={ol}",
            flush=True,
        )


if __name__ == "__main__":
    main()
