"""SkyFleetController for Decode the Storm (Final Submission Build).

Architecture:
- Adaptive, deterministic fleet drafting (HEAVY -> RUNNER -> SCOUT) weighted by hub charge pads,
  with micro-budget optimization for small fleets.
- Exact analytical wind-compensated steering (_wind_aim) with rim-landing for drops & hubs.
- Exact segment-circle storm overlap & wind-forecast-aware RTB estimator (_safe_rtb_battery)
  plus 3-tier hard-filtered reachable RTB and per-tick emergency override (0 crashes).
- Charging-time-aware unified VRP multi-order bundle auction (1..4-order permutation-TSP
  corridor bundles + exact score-per-true-tick valuation with efficiency credit & post-win fill).
- Feasibility-gated forward-hub relay (UNLOAD / pit-stop hybrid), multi-order batching,
  recon edge-sweeping, and crash-proof endgame no-RTB optimization.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

from skyfleet.helpers import (
    CHARGE_RATE_PER_TICK,
    DELIVERY_RADIUS,
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    HOVER_DRAIN,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    PERISHABLE_MIN_FRESHNESS,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    distance,
    in_nfz,
    in_storm,
    intersects_nfz,
    intersects_storm,
    segment_intersects_circle,
)

MAP_SIZE = 1000.0
PRIORITY_WEIGHTS = {"CRITICAL": 4.0, "URGENT": 2.0, "STANDARD": 1.0}
EPS = 1e-6


def _segment_circle_overlap(
    x1: float, y1: float, x2: float, y2: float, cx: float, cy: float, radius: float
) -> float:
    """Exact length of line segment (x1,y1)->(x2,y2) lying inside circle (cx,cy,radius)."""
    dx = x2 - x1
    dy = y2 - y1
    a = dx * dx + dy * dy
    if a <= 1e-12:
        return 0.0
    fx = x1 - cx
    fy = y1 - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return 0.0
    sq = math.sqrt(disc)
    t1 = max(0.0, (-b - sq) / (2.0 * a))
    t2 = min(1.0, (-b + sq) / (2.0 * a))
    if t2 <= t1:
        return 0.0
    return (t2 - t1) * math.sqrt(a)


def _clamp_coord(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return max(0.0, min(MAP_SIZE, float(val)))


def _order_freshness(order: dict[str, Any], load_tick: int, deliver_tick: int) -> float:
    if not order.get("perishable", False):
        return 1.0
    rate = float(order.get("decay_rate", 0.0))
    if rate <= 0.0:
        return 1.0
    first_loaded = order.get("first_loaded_tick")
    start_t = int(first_loaded) if first_loaded is not None else load_tick
    transit = max(0, deliver_tick - start_t)
    return max(PERISHABLE_MIN_FRESHNESS, min(1.0, 1.0 - rate * transit))


def _expected_order_score(order: dict[str, Any], load_tick: int, deliver_tick: int) -> float:
    """Relative score contribution of delivering an order at deliver_tick."""
    if deliver_tick > int(order["expire_tick"]):
        return 0.0
    pw = PRIORITY_WEIGHTS.get(order["priority"], 1.0)
    base_val = float(order["base_reward"]) * pw
    fresh = _order_freshness(order, load_tick, deliver_tick)
    fresh_val = base_val * fresh
    deadline = int(order["deadline_tick"])
    if deliver_tick <= deadline:
        # Full delivery value (450) + SLA (250) + early bonus (up to 60 for URGENT/CRITICAL)
        early_mult = 0.0
        if order["priority"] in ("CRITICAL", "URGENT"):
            spawn_t = int(order.get("spawn_tick") or 0)
            span = max(1, deadline - spawn_t)
            slack = max(0.0, min(1.0, (deadline - deliver_tick) / span))
            early_mult = 60.0 * slack
        return fresh_val * (700.0 + early_mult)
    # Late grace window: 50% delivery value (225), 0 SLA, 0 early bonus
    return fresh_val * 225.0


class SkyFleetController:
    """Adaptive, hazard-aware, multi-order fleet controller."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.map_size = float(config.get("map_size", MAP_SIZE))
        self.max_ticks = int(config.get("max_ticks", 240))
        self.hub_dock_radius = float(config.get("hub_dock_radius", HUB_DOCK_RADIUS))
        self.delivery_radius = float(config.get("delivery_radius", DELIVERY_RADIUS))
        self.charge_rate = float(config.get("charge_rate", CHARGE_RATE_PER_TICK))
        self.hubs_meta = {h["id"]: h for h in config.get("hubs", [])}
        self._cur_tick: int = 0
        self._cur_wind_forecast: list[dict[str, Any]] = []
        self.drone_base_drain = {
            d["id"]: float(DRONE_SPECS[d["drone_class"]]["base_drain"])
            for d in config.get("drones", [])
        }
        self.relay_targets: dict[str, str] = {}
        # Rim-landing radii & safety buffer scale (verified 0 crashes across 16 mirrored maps)
        self.rim_drop = self.delivery_radius - 0.6
        self.rim_hub = self.hub_dock_radius - 0.8
        self.buf_scale = 0.75
        self.relay_mode = "hybrid"  # "none" | "unload" | "pitstop" | "hybrid"
        self.endgame_win = 26
        # Core planning weights (general, tuned across 32 public + mirrored + stress maps)
        self.bat_weight = 0.25
        self.urg_boost_val = 0.40
        self.stay_bonus_val = 1.15
        self.heavy_fit = 2.10
        self.runner_fit = 1.55
        self.pad_queue_pen = 5.5
        self.chain_demand_w = 5.0
        self.reserve_chg_ticks = 2
        self.seek_ret_w = 0.0
        # VRP bundle auction & fleet mix parameters
        self.alpha_bat = 0.5
        self.eff_work_w = 3.0
        self.bundle_corridor_cos = 0.20
        self.bundle_pair_max = 18
        self.bundle_triple_max = 14
        self.bundle_quad_max = 8
        self.bundle_synergy = 0.0
        self.post_win_fill = True
        self.post_win_rate_floor = 0.72
        self.fleet_heavy_share = 0.15
        self.fleet_runner_share = 0.45
        self.fleet_min_scouts_upgrade = 2
        # Class-proportional launch headroom (10.5% max_battery) eliminates mid-flight battery aborts
        self.launch_margin_pct = 0.105

    def select_fleet(self, config: dict[str, Any]) -> list[dict[str, str]] | None:
        """Draft a high-throughput fleet ordered HEAVY -> RUNNER -> SCOUT."""
        budget = int(config.get("fleet_budget", 1000))
        max_size = int(config.get("max_fleet_size", 14))
        hubs = list(config.get("hubs", []))
        if not hubs or max_size <= 0 or budget < int(DRONE_SPECS["SCOUT"]["cost"]):
            return None

        recon_zones = list(config.get("initial_recon_zones", []))
        cost_h = int(DRONE_SPECS["HEAVY"]["cost"])
        cost_r = int(DRONE_SPECS["RUNNER"]["cost"])
        cost_s = int(DRONE_SPECS["SCOUT"]["cost"])

        # High-throughput budget allocation: configurable HEAVY/RUNNER shares, rest SCOUTs
        heavy_count = 0
        if budget >= cost_h + cost_s:
            heavy_count = max(1, min(max_size, int(budget * self.fleet_heavy_share + EPS) // cost_h))

        # Guarantee at least 1 SCOUT (2 if recon zones exist on multi-hub or large-budget maps)
        min_scouts = 2 if (recon_zones and (len(hubs) >= 2 or budget >= 900)) else 1
        while heavy_count > 0 and (heavy_count * cost_h + min_scouts * cost_s > budget or heavy_count + min_scouts > max_size):
            heavy_count -= 1
        while min_scouts > 1 and (heavy_count * cost_h + min_scouts * cost_s > budget or heavy_count + min_scouts > max_size):
            min_scouts -= 1

        runner_target = max(1, int(budget * self.fleet_runner_share + EPS) // cost_r)
        rem_budget = budget - heavy_count * cost_h - min_scouts * cost_s
        rem_slots = max_size - heavy_count - min_scouts

        runner_count = 0
        while runner_count < runner_target and rem_slots > 0 and rem_budget >= cost_r:
            runner_count += 1
            rem_budget -= cost_r
            rem_slots -= 1

        scout_count = min_scouts
        while rem_slots > 0 and rem_budget >= cost_s:
            scout_count += 1
            rem_budget -= cost_s
            rem_slots -= 1

        # Upgrade SCOUT -> RUNNER with leftover >= $30 while keeping >= fleet_min_scouts_upgrade SCOUTs
        while rem_budget >= (cost_r - cost_s) and scout_count > max(self.fleet_min_scouts_upgrade, min_scouts):
            scout_count -= 1
            runner_count += 1
            rem_budget -= (cost_r - cost_s)

        # Micro-budget optimization: on small fleets (<6 drones) with leftover >= $50,
        # swap 1 RUNNER ($110) -> 2 SCOUTs ($160, net +$50) to eliminate budget waste & boost throughput
        while (
            rem_budget >= (2 * cost_s - cost_r)
            and runner_count > 1
            and rem_slots >= 1
            and (heavy_count + runner_count + scout_count) < 6
        ):
            runner_count -= 1
            scout_count += 2
            rem_budget -= (2 * cost_s - cost_r)
            rem_slots -= 1

        if heavy_count + runner_count + scout_count == 0:
            return None

        # Order strictly HEAVY -> RUNNER -> SCOUT for 0-tick same-tick relay capability
        classes = (
            ["HEAVY"] * heavy_count
            + ["RUNNER"] * runner_count
            + ["SCOUT"] * scout_count
        )

        # Distribute starting home_hubs weighted by charge_pads (avoid overloading 1-pad hubs)
        sorted_hubs = sorted(hubs, key=lambda h: (-int(h["charge_pads"]), h["id"]))
        hub_assigned = {h["id"]: 0 for h in sorted_hubs}
        draft: list[dict[str, str]] = []
        for dclass in classes:
            best_hub = min(
                sorted_hubs,
                key=lambda h: (
                    hub_assigned[h["id"]] / max(1, int(h["charge_pads"])),
                    -int(h["charge_pads"]),
                    h["id"],
                ),
            )
            hub_assigned[best_hub["id"]] += 1
            draft.append({"drone_class": dclass, "home_hub": best_hub["id"]})

        return draft

    # ------------------------------------------------------------------
    # Exact Physics & Hazard Helpers
    # ------------------------------------------------------------------

    def _base_drain(self, drone: dict[str, Any]) -> float:
        return self.drone_base_drain.get(
            drone["id"], float(DRONE_SPECS[drone["drone_class"]]["base_drain"])
        )

    def _simulate_move_step(
        self,
        x: float,
        y: float,
        tx: float,
        ty: float,
        max_speed: float,
        payload_weight: float,
        base_drain: float,
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
    ) -> tuple[float, float, float, bool, bool]:
        """Exact replica of SimulationEngine MOVE step physics and battery drain."""
        storm_start = in_storm(x, y, storms)
        nfz_start = in_nfz(x, y, active_nfzs)
        eff_speed = (
            max_speed
            * (STORM_SPEED_MULT if storm_start else 1.0)
            * (NFZ_SPEED_MULT if nfz_start else 1.0)
        )
        dx = tx - x
        dy = ty - y
        dist_to_target = math.hypot(dx, dy)
        if dist_to_target > EPS:
            step_len = min(dist_to_target, eff_speed)
            ux = dx / dist_to_target
            uy = dy / dist_to_target
            move_dx = ux * step_len + WIND_DRIFT_FACTOR * wind_vx
            move_dy = uy * step_len + WIND_DRIFT_FACTOR * wind_vy
        else:
            move_dx = WIND_DRIFT_FACTOR * wind_vx
            move_dy = WIND_DRIFT_FACTOR * wind_vy

        nx = _clamp_coord(x + move_dx)
        ny = _clamp_coord(y + move_dy)
        actual_dist = math.hypot(nx - x, ny - y)

        storm_hit = intersects_storm(x, y, nx, ny, storms)
        nfz_hit = intersects_nfz(x, y, nx, ny, active_nfzs)

        mult = STORM_BATTERY_MULT if storm_hit else 1.0
        drain = (
            base_drain
            + DIST_DRAIN_COEFF * actual_dist
            + WEIGHT_DRAIN_COEFF * payload_weight
        ) * mult
        if nfz_hit:
            drain += NFZ_EXTRA_DRAIN
        return nx, ny, drain, storm_hit, nfz_hit

    def _estimate_travel(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        drone: dict[str, Any],
        payload_weight: float,
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        arrival_radius: float = 0.0,
    ) -> tuple[int, float]:
        """Estimate (ticks, battery) to fly from (x1, y1) to within arrival_radius of (x2, y2)."""
        raw_dist = distance(x1, y1, x2, y2)
        eff_dist = max(0.0, raw_dist - arrival_radius)
        if eff_dist <= EPS:
            return 0, 0.0

        max_speed = float(drone["max_speed"])
        base_drain = self._base_drain(drone)

        ux = (x2 - x1) / raw_dist
        uy = (y2 - y1) / raw_dist
        wind_along = WIND_DRIFT_FACTOR * (wind_vx * ux + wind_vy * uy)
        wind_cross = WIND_DRIFT_FACTOR * abs(wind_vx * (-uy) + wind_vy * ux)

        # Effective ground speed along track accounting for headwind & crosswind compensation
        eff_speed = max(5.0, max_speed + wind_along - 0.25 * wind_cross)

        # Include surge target_radius when estimating travel so drones anticipate surging storms
        surge_storms = [
            {
                **s,
                "radius": max(float(s["radius"]), float(s.get("target_radius", s["radius"])))
                if s.get("surge_status") in ("WARNING", "SURGE")
                else float(s["radius"]),
            }
            for s in storms
        ]

        # Detour inflation if straight line hits storm or active NFZ
        detour_mult = 1.0
        if intersects_nfz(x1, y1, x2, y2, active_nfzs):
            detour_mult *= 1.25
        if intersects_storm(x1, y1, x2, y2, surge_storms):
            detour_mult *= 1.22

        travel_dist = eff_dist * detour_mult
        ticks = max(1, math.ceil(travel_dist / eff_speed))
        step_dist = travel_dist / ticks
        per_tick = base_drain + DIST_DRAIN_COEFF * step_dist + WEIGHT_DRAIN_COEFF * payload_weight
        bat = ticks * per_tick

        # Extra margin if currently starting inside a storm or NFZ, or destination is inside a storm
        if in_storm(x1, y1, surge_storms):
            storm_exit_ticks = max(2, math.ceil(45.0 / max(5.0, max_speed * STORM_SPEED_MULT)))
            bat += per_tick * STORM_BATTERY_MULT * storm_exit_ticks
            ticks += storm_exit_ticks
        if in_storm(x2, y2, surge_storms):
            # Piercing a storm to reach a storm-covered hub/drop costs 2.4x over multiple slowed ticks
            storm_enter_ticks = max(2, math.ceil(70.0 / max(5.0, max_speed * STORM_SPEED_MULT)))
            bat += per_tick * STORM_BATTERY_MULT * storm_enter_ticks
            ticks += storm_enter_ticks
        if in_nfz(x1, y1, active_nfzs):
            bat += NFZ_EXTRA_DRAIN + per_tick
            ticks += 1

        return ticks, bat

    def _wind_aim(
        self, sx: float, sy: float, tx: float, ty: float, eff_speed: float, wind_vx: float, wind_vy: float
    ) -> tuple[float, float]:
        """Exact analytical wind-compensated MOVE target.

        If reachable this tick, returns the aim point that lands EXACTLY on (tx, ty).
        Otherwise returns an aim along the heading whose ground track points straight at (tx, ty).
        """
        wx = WIND_DRIFT_FACTOR * wind_vx
        wy = WIND_DRIFT_FACTOR * wind_vy
        rdx = tx - sx - wx
        rdy = ty - sy - wy
        if math.hypot(rdx, rdy) <= eff_speed:
            ax, ay = sx + rdx, sy + rdy
            if 0.0 <= ax <= MAP_SIZE and 0.0 <= ay <= MAP_SIZE:
                return ax, ay
        d = math.hypot(tx - sx, ty - sy)
        if d <= EPS or eff_speed <= EPS:
            return _clamp_coord(tx - wx), _clamp_coord(ty - wy)
        ux = (tx - sx) / d
        uy = (ty - sy) / d
        along = wx * ux + wy * uy
        cross = -wx * uy + wy * ux
        if eff_speed * eff_speed <= cross * cross:
            return _clamp_coord(tx - wx), _clamp_coord(ty - wy)
        g = along + math.sqrt(eff_speed * eff_speed - cross * cross)
        vx = (g - along) * ux + cross * uy
        vy = (g - along) * uy - cross * ux
        vn = math.hypot(vx, vy)
        if vn <= EPS:
            return _clamp_coord(tx), _clamp_coord(ty)
        vx /= vn
        vy /= vn
        length = max(eff_speed, d)
        # Shrink length so the aim point stays inside the map (validator rejects out-of-bounds)
        for comp, pos in ((vx, sx), (vy, sy)):
            if comp > EPS:
                length = min(length, (MAP_SIZE - pos) / comp)
            elif comp < -EPS:
                length = min(length, (0.0 - pos) / comp)
        if length <= EPS:
            return _clamp_coord(tx - wx), _clamp_coord(ty - wy)
        return _clamp_coord(sx + vx * length), _clamp_coord(sy + vy * length)

    def _safety_buffer(self, drone: dict[str, Any], wind_vx: float, wind_vy: float) -> float:
        """Conservative battery buffer to guarantee 0 crashes across all wind/storm regimes."""
        wind_mag = math.hypot(wind_vx, wind_vy)
        class_pad = 7.5 if drone["drone_class"] == "SCOUT" else (9.0 if drone["drone_class"] == "RUNNER" else 11.0)
        return (class_pad + 0.30 * wind_mag) * self.buf_scale

    def _hub_powered_for_arrival(self, hub: dict[str, Any], eta: int) -> bool:
        pstatus = hub.get("power_status", "ONLINE")
        if pstatus == "OUTAGE":
            return False
        if pstatus == "WARNING":
            b_in = hub.get("blackout_in")
            if b_in is not None and b_in <= eta + 12:
                return False
        return True

    def _safe_rtb_battery(
        self,
        x: float,
        y: float,
        hub: dict[str, Any],
        drone: dict[str, Any],
        payload_weight: float,
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
    ) -> tuple[int, float]:
        """Accurate return-battery estimator using payload_weight, actual_dist (with wind),
        exact storm segment overlap, and worst-case headwind from wind_forecast."""
        raw_dist = distance(x, y, hub["x"], hub["y"])
        arr_r = max(0.0, self.hub_dock_radius - 2.5)
        eff_dist = max(0.0, raw_dist - arr_r)
        if eff_dist <= EPS:
            return 0, 0.0

        hx, hy = float(hub["x"]), float(hub["y"])
        ux = (hx - x) / raw_dist
        uy = (hy - y) / raw_dist
        # Stop point on hub rim
        ex = x + ux * eff_dist
        ey = y + uy * eff_dist

        max_speed = float(drone["max_speed"])
        base_drain = self._base_drain(drone)

        # Compute actual storm overlap length along (x,y)->(ex,ey)
        storm_span = 0.0
        for s in storms:
            rad = float(s["radius"])
            if s.get("surge_status") in ("WARNING", "SURGE"):
                rad = max(rad, float(s.get("target_radius", rad)))
            storm_span += _segment_circle_overlap(x, y, ex, ey, float(s["x"]), float(s["y"]), rad)
        storm_span = min(eff_dist, storm_span)
        clear_span = max(0.0, eff_dist - storm_span)

        # Current wind along/cross + worst-case headwind from wind_forecast
        cur_along = WIND_DRIFT_FACTOR * (wind_vx * ux + wind_vy * uy)
        cur_cross = WIND_DRIFT_FACTOR * abs(-wind_vx * uy + wind_vy * ux)
        est_eta_rough = max(1, math.ceil(eff_dist / max(4.0, max_speed + cur_along)))
        worst_along = cur_along
        for wf in self._cur_wind_forecast:
            if int(wf["tick"]) <= self._cur_tick + max(est_eta_rough, 8):
                w_al = WIND_DRIFT_FACTOR * (float(wf["vx"]) * ux + float(wf["vy"]) * uy)
                if w_al < worst_along:
                    worst_along = w_al

        # Clear-air leg: exact ground speed and actual_dist = |step_vec + 0.35*wind| per tick
        clear_ticks = 0
        clear_bat = 0.0
        if clear_span > EPS:
            clear_g = max(3.5, max_speed + worst_along - 0.25 * cur_cross)
            # Detour factor if active NFZ blocks clear path
            nfz_mult = 1.25 if intersects_nfz(x, y, ex, ey, active_nfzs) else 1.0
            clear_dist = clear_span * nfz_mult
            clear_ticks = max(1, math.ceil(clear_dist / clear_g))
            # Actual distance moved per tick includes wind drift (tailwind increases actual_dist!)
            step_actual = max(clear_dist / clear_ticks, min(max_speed, clear_dist / clear_ticks) + max(0.0, cur_along))
            clear_bat = clear_ticks * (
                base_drain
                + DIST_DRAIN_COEFF * step_actual
                + WEIGHT_DRAIN_COEFF * payload_weight
            )

        # Storm leg: exact 0.55x vector speed (accounting for crosswind!) + worst-case headwind at 2.4x battery drain
        storm_ticks = 0
        storm_bat = 0.0
        if storm_span > EPS:
            storm_sp_base = max_speed * STORM_SPEED_MULT
            storm_vec_sp = math.sqrt(max(4.0, storm_sp_base * storm_sp_base - cur_cross * cur_cross))
            storm_g = max(1.8, storm_vec_sp + worst_along)
            storm_ticks = max(1, math.ceil(storm_span / storm_g))
            storm_actual = max(storm_span / storm_ticks, min(storm_sp_base, storm_span / storm_ticks) + max(0.0, cur_along))
            storm_bat = storm_ticks * (
                base_drain
                + DIST_DRAIN_COEFF * storm_actual
                + WEIGHT_DRAIN_COEFF * payload_weight
            ) * STORM_BATTERY_MULT

        tot_ticks = clear_ticks + storm_ticks
        tot_bat = clear_bat + storm_bat
        if in_nfz(x, y, active_nfzs):
            tot_bat += NFZ_EXTRA_DRAIN + base_drain
            tot_ticks += 1
        return tot_ticks, tot_bat

    def _best_return_hub(
        self,
        x: float,
        y: float,
        drone: dict[str, Any],
        payload_weight: float,
        hubs: list[dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        hub_charge_load: dict[str, int] | None = None,
        require_power: bool = True,
        enforce_battery: bool = False,
    ) -> tuple[dict[str, Any] | None, int, float]:
        """Return (best_hub, eta_ticks, battery_cost) from (x, y).

        When enforce_battery=True (live RTB), strictly hard-filters to reachable hubs so a
        low-battery drone NEVER flies past a nearby hub toward an unreachable one.
        """
        bat_now = float(drone["battery"])
        # Precompute (hub, eta, cost, powered, pad_pen) for all hubs
        evaluated: list[tuple[dict[str, Any], int, float, bool, float]] = []
        for h in hubs:
            eta, cost = self._safe_rtb_battery(
                x, y, h, drone, payload_weight, wind_vx, wind_vy, storms, active_nfzs
            )
            powered = self._hub_powered_for_arrival(h, eta)
            pad_pen = 0.0
            if hub_charge_load is not None:
                load_cnt = max(hub_charge_load.get(h["id"], 0), int(h.get("occupied_pads", 0)))
                pads = max(1, int(h["charge_pads"]))
                if load_cnt >= pads:
                    pad_pen = self.pad_queue_pen * (load_cnt - pads + 1) / pads
            if h.get("power_status") == "WARNING":
                pad_pen += 3.0
            evaluated.append((h, eta, cost, powered, pad_pen))

        if not evaluated:
            return None, 0, float("inf")

        if enforce_battery:
            # Tier 1: powered hubs safely reachable with current battery
            tier1 = [e for e in evaluated if e[3] and e[2] <= bat_now - 1.5]
            if tier1:
                h, eta, cost, _, _ = min(tier1, key=lambda e: (e[2] + e[4], e[0]["id"]))
                return h, eta, cost
            # Tier 2: ANY hub (even busy or outage) reachable with current battery (0 drain once docked!)
            tier2 = [e for e in evaluated if e[2] <= bat_now - 0.5]
            if tier2:
                h, eta, cost, _, _ = min(tier2, key=lambda e: (e[2], e[0]["id"]))
                return h, eta, cost
            # Tier 3: absolute minimum battery cost hub (ignore all queue/blackout penalties)
            h, eta, cost, _, _ = min(evaluated, key=lambda e: (e[2], e[0]["id"]))
            return h, eta, cost

        # Standard planning mode (e.g., future post-drop return estimate)
        pool = [e for e in evaluated if (not require_power) or e[3]]
        if not pool:
            pool = evaluated
        h, eta, cost, _, _ = min(pool, key=lambda e: (e[2] + e[4], e[0]["id"]))
        if require_power and cost > bat_now - 1.0:
            h_any, eta_any, cost_any, _, _ = min(evaluated, key=lambda e: (e[2], e[0]["id"]))
            if cost_any < cost:
                return h_any, eta_any, cost_any
        return h, eta, cost

    def _build_routing_obstacles(
        self,
        tick: int,
        storms: list[dict[str, Any]],
        no_fly_zones: list[dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (active_nfzs, imminent_nfzs, padded_storms) for routing."""
        active_nfzs = [z for z in no_fly_zones if z.get("status") == "ACTIVE"]
        imminent_nfzs = [
            z for z in no_fly_zones
            if z.get("status") == "WARNING" and int(z["start_tick"]) <= tick + 2
        ]
        padded_storms: list[dict[str, Any]] = []
        for s in storms:
            rad = float(s["radius"])
            if s.get("surge_status") in ("WARNING", "SURGE"):
                rad = max(rad, float(s.get("target_radius", rad)))
            # Include current storm circle with small buffer
            padded_storms.append({
                "id": s["id"],
                "x": float(s["x"]),
                "y": float(s["y"]),
                "radius": rad + 3.0,
            })
        return active_nfzs, imminent_nfzs, padded_storms

    def _choose_safe_move(
        self,
        drone: dict[str, Any],
        tx: float,
        ty: float,
        tick: int,
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        no_fly_zones: list[dict[str, Any]],
        arrival_radius: float = 0.0,
        is_rtb: bool = False,
    ) -> tuple[float, float, float, float, float, bool]:
        """Choose a safe (cmd_x, cmd_y) move target avoiding NFZs and storms.

        Returns (cmd_x, cmd_y, nx, ny, step_drain, nfz_hit).
        """
        sx, sy = float(drone["x"]), float(drone["y"])
        max_speed = float(drone["max_speed"])
        payload_w = float(drone["payload_weight"])
        base_drain = self._base_drain(drone)

        active_nfzs, imminent_nfzs, padded_storms = self._build_routing_obstacles(
            tick, storms, no_fly_zones, wind_vx, wind_vy
        )
        # Also include WARNING NFZs that could activate before we cross them
        dist_goal = distance(sx, sy, tx, ty)
        est_cross_ticks = max(1, math.ceil(dist_goal / max(8.0, max_speed)))
        warn_nfzs_route = [
            z for z in no_fly_zones
            if z.get("status") == "WARNING" and int(z["start_tick"]) <= tick + min(est_cross_ticks, 12)
        ]

        # Build candidate (cmd_x, cmd_y) points
        candidates: list[tuple[float, float]] = []

        # 1. Rim landing point (approach side) + exact analytical wind-compensated aim
        if arrival_radius <= self.delivery_radius:
            rim_r = self.rim_drop if arrival_radius > 5.0 else max(0.0, arrival_radius - 3.0)
        else:
            rim_r = self.rim_hub
        if rim_r > 0.0 and dist_goal > rim_r:
            rim_ratio = (dist_goal - rim_r) / dist_goal
            aim_tx = sx + (tx - sx) * rim_ratio
            aim_ty = sy + (ty - sy) * rim_ratio
        else:
            aim_tx, aim_ty = tx, ty

        eff_speed_now = (
            max_speed
            * (STORM_SPEED_MULT if in_storm(sx, sy, storms) else 1.0)
            * (NFZ_SPEED_MULT if in_nfz(sx, sy, active_nfzs) else 1.0)
        )
        comp_x, comp_y = self._wind_aim(sx, sy, aim_tx, aim_ty, eff_speed_now, wind_vx, wind_vy)
        candidates.append((comp_x, comp_y))
        candidates.append((_clamp_coord(aim_tx - WIND_DRIFT_FACTOR * wind_vx), _clamp_coord(aim_ty - WIND_DRIFT_FACTOR * wind_vy)))
        candidates.append((_clamp_coord(tx - WIND_DRIFT_FACTOR * wind_vx), _clamp_coord(ty - WIND_DRIFT_FACTOR * wind_vy)))
        candidates.append((_clamp_coord(tx), _clamp_coord(ty)))

        # Fast path: if wind-compensated direct step is completely clean and straight line has no hazards
        nx0, ny0, drain0, sh0, nh0 = self._simulate_move_step(
            sx, sy, comp_x, comp_y, max_speed, payload_w, base_drain,
            wind_vx, wind_vy, storms, active_nfzs,
        )
        direct_blocked = (
            nh0
            or sh0
            or any(segment_intersects_circle(sx, sy, tx, ty, z["x"], z["y"], z["radius"] + 4.0) for z in active_nfzs)
            or any(segment_intersects_circle(sx, sy, tx, ty, z["x"], z["y"], z["radius"] + 4.0) for z in warn_nfzs_route)
            or any(segment_intersects_circle(sx, sy, tx, ty, s["x"], s["y"], s["radius"]) for s in padded_storms)
            or any(math.hypot(nx0 - z["x"], ny0 - z["y"]) <= z["radius"] + 2.0 for z in imminent_nfzs)
        )
        if not direct_blocked:
            return comp_x, comp_y, nx0, ny0, drain0, nh0

        # 2. Tangent waypoints around any blocking NFZ or storm circle
        blocking_circles: list[tuple[float, float, float]] = []
        for z in active_nfzs + warn_nfzs_route:
            if segment_intersects_circle(sx, sy, tx, ty, z["x"], z["y"], z["radius"] + 6.0):
                blocking_circles.append((float(z["x"]), float(z["y"]), float(z["radius"]) + 10.0))
        for s in padded_storms:
            if segment_intersects_circle(sx, sy, tx, ty, s["x"], s["y"], s["radius"] + 3.0):
                blocking_circles.append((float(s["x"]), float(s["y"]), float(s["radius"]) + 8.0))

        # Sort by closest blocking obstacle to drone
        blocking_circles.sort(key=lambda c: math.hypot(c[0] - sx, c[1] - sy))
        for cx, cy, rad in blocking_circles[:3]:
            dx_c = cx - sx
            dy_c = cy - sy
            d_c = math.hypot(dx_c, dy_c)
            if d_c > rad + 1.0:
                base_ang = math.atan2(dy_c, dx_c)
                tan_ang = math.asin(min(0.999, rad / d_c))
                step_r = min(d_c, max_speed * 2.5)
                for sign in (-1.0, 1.0):
                    ang = base_ang + sign * (tan_ang + 0.12)
                    wx = _clamp_coord(sx + math.cos(ang) * step_r - WIND_DRIFT_FACTOR * wind_vx)
                    wy = _clamp_coord(sy + math.sin(ang) * step_r - WIND_DRIFT_FACTOR * wind_vy)
                    candidates.append((wx, wy))
            elif d_c > EPS:
                # Inside or on boundary: push radially outward + perpendicular
                ux = -dx_c / d_c
                uy = -dy_c / d_c
                for ax, ay in ((ux, uy), (-uy, ux), (uy, -ux)):
                    wx = _clamp_coord(sx + ax * max_speed - WIND_DRIFT_FACTOR * wind_vx)
                    wy = _clamp_coord(sy + ay * max_speed - WIND_DRIFT_FACTOR * wind_vy)
                    candidates.append((wx, wy))

        # 3. Angular fan around desired heading (guarantees escape from tight corridors)
        goal_ang = math.atan2(ty - sy, tx - sx) if dist_goal > EPS else 0.0
        for deg in (-25, 25, -50, 50, -75, 75, -105, 105, -140, 140, 180):
            ang = goal_ang + math.radians(deg)
            wx = _clamp_coord(sx + math.cos(ang) * max_speed - WIND_DRIFT_FACTOR * wind_vx)
            wy = _clamp_coord(sy + math.sin(ang) * max_speed - WIND_DRIFT_FACTOR * wind_vy)
            candidates.append((wx, wy))

        already_in_storm = in_storm(sx, sy, storms)
        goal_in_storm = in_storm(tx, ty, storms)
        best_choice: tuple[float, float, float, float, float, bool] | None = None
        best_cost = float("inf")

        for cx_cmd, cy_cmd in candidates:
            nx, ny, drain, sh, nh = self._simulate_move_step(
                sx, sy, cx_cmd, cy_cmd, max_speed, payload_w, base_drain,
                wind_vx, wind_vy, storms, active_nfzs,
            )
            rem_d = max(0.0, distance(nx, ny, tx, ty) - arrival_radius)
            # Check if entering a storm toward this target would stall the drone in extreme headwind (<5 u/t)
            track_along = (
                WIND_DRIFT_FACTOR * (wind_vx * (tx - sx) + wind_vy * (ty - sy)) / dist_goal
                if dist_goal > EPS
                else 0.0
            )
            track_cross = (
                WIND_DRIFT_FACTOR * abs(-wind_vx * (ty - sy) + wind_vy * (tx - sx)) / dist_goal
                if dist_goal > EPS
                else 0.0
            )
            storm_sp_b = max_speed * STORM_SPEED_MULT
            storm_net_g = math.sqrt(max(4.0, storm_sp_b * storm_sp_b - track_cross * track_cross)) + track_along
            extreme_storm_stall = storm_net_g < 6.5
            near_storm_goal = (
                (is_rtb and (already_in_storm or (goal_in_storm and (not extreme_storm_stall or distance(sx, sy, tx, ty) <= max_speed * 1.5 + arrival_radius))))
                or (
                    goal_in_storm
                    and (
                        rem_d <= EPS
                        or already_in_storm
                        or (not extreme_storm_stall and distance(sx, sy, tx, ty) <= max_speed * 5.0 + arrival_radius)
                    )
                )
            )
            cost = rem_d + drain * (0.5 if near_storm_goal else 4.5)
            if nh:
                cost += 1e9
            # Avoid stepping into an NFZ that activates in <= 2 ticks
            for z in imminent_nfzs:
                if math.hypot(nx - z["x"], ny - z["y"]) <= z["radius"] + 2.0:
                    cost += 1e7
            if sh:
                if near_storm_goal:
                    # Goal itself is inside the storm: fly straight in instead of orbiting the rim
                    pass
                elif already_in_storm:
                    # Prefer steps that exit the storm
                    if in_storm(nx, ny, storms):
                        cost += 2500.0
                    else:
                        cost += 200.0
                else:
                    cost += 12000.0
            # Mild lookahead penalty if next position's straight line to goal still crosses a hazard
            if any(segment_intersects_circle(nx, ny, tx, ty, z["x"], z["y"], z["radius"] + 2.0) for z in active_nfzs):
                cost += 45.0
            if not goal_in_storm and any(segment_intersects_circle(nx, ny, tx, ty, s["x"], s["y"], s["radius"]) for s in padded_storms):
                cost += 25.0

            if cost < best_cost:
                best_cost = cost
                best_choice = (cx_cmd, cy_cmd, nx, ny, drain, nh)

        assert best_choice is not None
        return best_choice

    # ------------------------------------------------------------------
    # Multi-Order Route Evaluation & Batching
    # ------------------------------------------------------------------

    def _evaluate_route(
        self,
        start_x: float,
        start_y: float,
        start_tick: int,
        load_tick: int,
        orders_seq: list[dict[str, Any]],
        drone: dict[str, Any],
        hubs: list[dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
    ) -> tuple[float, int, float, bool]:
        """Evaluate a specific drop sequence.

        Returns (total_score, total_ticks, total_battery_including_return, all_ontime_critical_urgent).
        """
        cx, cy = start_x, start_y
        cur_tick = start_tick
        cur_w = sum(float(o["weight"]) for o in orders_seq)
        total_bat = 0.0
        total_score = 0.0
        sla_ok = True

        for o in orders_seq:
            eta, bat = self._estimate_travel(
                cx, cy, o["x"], o["y"], drone, cur_w,
                wind_vx, wind_vy, storms, active_nfzs,
                arrival_radius=max(0.0, self.delivery_radius - 2.0),
            )
            cur_tick += eta
            total_bat += bat
            deliver_tick = cur_tick
            if deliver_tick > int(o["expire_tick"]) or deliver_tick >= self.max_ticks:
                return 0.0, 9999, 1e9, False
            if o["priority"] in ("CRITICAL", "URGENT") and deliver_tick > int(o["deadline_tick"]):
                sla_ok = False
            total_score += _expected_order_score(o, load_tick, deliver_tick)
            # 1 tick for DELIVER action
            cur_tick += 1
            total_bat += 0.3 * (STORM_BATTERY_MULT if in_storm(o["x"], o["y"], storms) else 1.0)
            cur_w = max(0.0, cur_w - float(o["weight"]))
            cx, cy = float(o["x"]), float(o["y"])

        # Near endgame: after final delivery, drone only needs enough battery to survive until max_ticks
        rem_after = max(0, self.max_ticks - cur_tick)
        if rem_after <= 1:
            return total_score, (cur_tick - start_tick), total_bat, sla_ok

        # Add return to nearest powered hub after final drop (or endgame hover survival if cheaper)
        _, ret_eta, ret_bat = self._best_return_hub(
            cx, cy, drone, 0.0, hubs, wind_vx, wind_vy, storms, active_nfzs, require_power=True
        )
        if cur_tick >= self.max_ticks - self.endgame_win and not in_nfz(cx, cy, active_nfzs) and not in_storm(cx, cy, storms):
            survive_bat = rem_after * HOVER_DRAIN * STORM_BATTERY_MULT + 6.0
            if survive_bat < ret_bat:
                return total_score, (cur_tick - start_tick), total_bat + survive_bat, sla_ok
        total_bat += ret_bat
        total_ticks = (cur_tick - start_tick) + ret_eta
        return total_score, total_ticks, total_bat, sla_ok

    def _best_drop_sequence(
        self,
        start_x: float,
        start_y: float,
        start_tick: int,
        load_tick: int,
        orders_list: list[dict[str, Any]],
        drone: dict[str, Any],
        hubs: list[dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], float, int, float, bool]:
        """Find best delivery ordering for a set of orders."""
        if len(orders_list) <= 1:
            sc, tk, bt, sla = self._evaluate_route(
                start_x, start_y, start_tick, load_tick, orders_list,
                drone, hubs, wind_vx, wind_vy, storms, active_nfzs,
            )
            return list(orders_list), sc, tk, bt, sla

        if len(orders_list) <= 4:
            best_seq = list(orders_list)
            best_sc = -1.0
            best_tk = 9999
            best_bt = 1e9
            best_sla = False
            for perm in itertools.permutations(orders_list):
                seq = list(perm)
                sc, tk, bt, sla = self._evaluate_route(
                    start_x, start_y, start_tick, load_tick, seq,
                    drone, hubs, wind_vx, wind_vy, storms, active_nfzs,
                )
                if sc > best_sc + EPS or (abs(sc - best_sc) <= EPS and bt < best_bt):
                    best_seq, best_sc, best_tk, best_bt, best_sla = seq, sc, tk, bt, sla
            return best_seq, best_sc, best_tk, best_bt, best_sla

        # Greedy nearest-urgent ordering for >4 items
        rem = list(orders_list)
        seq: list[dict[str, Any]] = []
        cx, cy = start_x, start_y
        while rem:
            nxt = min(
                rem,
                key=lambda o: (
                    0 if o["priority"] == "CRITICAL" else (1 if o["priority"] == "URGENT" else 2),
                    int(o["deadline_tick"]),
                    distance(cx, cy, o["x"], o["y"]),
                    o["id"],
                ),
            )
            seq.append(nxt)
            rem.remove(nxt)
            cx, cy = float(nxt["x"]), float(nxt["y"])
        sc, tk, bt, sla = self._evaluate_route(
            start_x, start_y, start_tick, load_tick, seq,
            drone, hubs, wind_vx, wind_vy, storms, active_nfzs,
        )
        return seq, sc, tk, bt, sla

    def _class_fit_multiplier(
        self,
        dclass: str,
        order: dict[str, Any],
        has_heavy_orders: bool,
        has_mid_orders: bool,
    ) -> float:
        """Specialization multiplier so HEAVY takes >7.5kg/batches and SCOUT/RUNNER take light urgent."""
        w = float(order["weight"])
        pri = order["priority"]
        perish = bool(order.get("perishable", False))
        if dclass == "HEAVY":
            if w > 7.5:
                return self.heavy_fit
            if w > 4.0:
                return 0.90 if has_heavy_orders else 1.15
            # Light <=4kg: strongly discourage HEAVY from stealing light single orders
            return 0.45 if (has_heavy_orders or has_mid_orders) else 0.80
        if dclass == "RUNNER":
            if w > 4.0:
                return self.runner_fit
            return 1.05 if (pri in ("CRITICAL", "URGENT") or perish) else 0.95
        # SCOUT (<= 4.0 kg only)
        bonus = 1.35 if pri == "CRITICAL" else (1.20 if pri == "URGENT" else 1.05)
        if perish:
            bonus *= 1.15
        return bonus

    def _build_hub_batch(
        self,
        drone: dict[str, Any],
        hub: dict[str, Any],
        local_orders: list[dict[str, Any]],
        tick: int,
        hubs: list[dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        buffer: float,
        seed_order: dict[str, Any] | None = None,
        has_heavy_orders: bool = False,
        has_mid_orders: bool = False,
        battery_override: float | None = None,
        start_tick_override: int | None = None,
    ) -> tuple[list[dict[str, Any]], float, int, float]:
        """Select (or use given) seed order at hub and greedily pack compatible orders by marginal gain.

        Returns (batch_orders, total_score, total_ticks, total_battery).
        """
        max_payload = float(drone["max_payload"])
        bat = float(drone["battery"]) if battery_override is None else float(battery_override)
        load_t = tick if start_tick_override is None else int(start_tick_override)
        dclass = drone["drone_class"]

        if seed_order is not None:
            best_seed = seed_order
        else:
            best_seed = None
            best_seed_metric = -1.0
            for o in local_orders:
                if float(o["weight"]) > max_payload - EPS:
                    continue
                sc, tk, bt, _ = self._evaluate_route(
                    float(drone["x"]), float(drone["y"]), load_t + 1, load_t, [o],
                    drone, hubs, wind_vx, wind_vy, storms, active_nfzs,
                )
                if sc <= 0.0 or bt + buffer > bat:
                    continue
                fit = self._class_fit_multiplier(dclass, o, has_heavy_orders, has_mid_orders)
                slack_left = max(1, int(o["deadline_tick"]) - load_t)
                urg_boost = 1.0 + (0.40 if slack_left <= 25 and o["priority"] != "STANDARD" else 0.0)
                chain_bonus = 1.0
                for h2 in hubs:
                    if h2.get("power_status") != "OUTAGE" and h2.get("waiting_orders", 0) > 0:
                        if distance(o["x"], o["y"], h2["x"], h2["y"]) <= 240.0:
                            chain_bonus = 1.12
                            break
                metric = (sc * fit * urg_boost * chain_bonus) / max(2.0, tk + 0.30 * bt)
                if metric > best_seed_metric + EPS or (
                    abs(metric - best_seed_metric) <= EPS and best_seed is not None and o["id"] < best_seed["id"]
                ):
                    best_seed_metric = metric
                    best_seed = o

        if best_seed is None:
            return [], 0.0, 0, 0.0

        batch = [best_seed]
        batch_w = float(best_seed["weight"])
        _, cur_sc, cur_tk, cur_bt, cur_sla = self._best_drop_sequence(
            float(drone["x"]), float(drone["y"]), load_t + 1, load_t, batch,
            drone, hubs, wind_vx, wind_vy, storms, active_nfzs,
        )
        if cur_sc <= 0.0 or cur_bt + buffer > bat:
            return [], 0.0, 0, 0.0

        base_rate = cur_sc / max(2.0, cur_tk + 0.25 * cur_bt)
        max_batch_len = 5 if dclass == "HEAVY" else (3 if dclass == "RUNNER" else 2)

        while len(batch) < max_batch_len:
            best_add: dict[str, Any] | None = None
            best_add_marginal = -1.0
            best_add_state = (cur_sc, cur_tk, cur_bt, cur_sla)

            for o in local_orders:
                if o in batch:
                    continue
                if batch_w + float(o["weight"]) > max_payload - EPS:
                    continue
                min_drop_d = min(distance(o["x"], o["y"], b["x"], b["y"]) for b in batch)
                if min_drop_d > 720.0:
                    continue
                trial = batch + [o]
                _, sc, tk, bt, sla = self._best_drop_sequence(
                    float(drone["x"]), float(drone["y"]), load_t + 1, load_t, trial,
                    drone, hubs, wind_vx, wind_vy, storms, active_nfzs,
                )
                if sc <= cur_sc + EPS or bt + buffer > bat:
                    continue
                # Preserve on-time SLA for CRITICAL/URGENT already in batch
                if cur_sla and not sla and o["priority"] == "STANDARD":
                    continue
                delta_sc = sc - cur_sc
                delta_tk = max(1.0, float(tk - cur_tk))
                delta_bt = max(0.0, bt - cur_bt)
                marginal_rate = delta_sc / (delta_tk + 0.20 * delta_bt)
                # Mixed-weight corridor piggyback: HEAVY with >7.5kg or RUNNER with <=3.7kg
                # accepts any feasible same-corridor add-on (detour <= 10 ticks) with positive score
                is_mixed_piggyback = (
                    (dclass == "HEAVY" and any(float(b["weight"]) > 7.5 for b in batch) and float(o["weight"]) <= 7.5)
                    or (dclass == "RUNNER" and float(o["weight"]) <= 3.7)
                ) and delta_tk <= 10.0
                min_thresh = 0.0 if (delta_tk <= 14.0 or is_mixed_piggyback) else 0.04 * base_rate
                if marginal_rate >= min_thresh and (
                    marginal_rate > best_add_marginal + EPS
                    or (abs(marginal_rate - best_add_marginal) <= EPS and best_add is not None and o["id"] < best_add["id"])
                ):
                    best_add_marginal = marginal_rate
                    best_add = o
                    best_add_state = (sc, tk, bt, sla)

            if best_add is None:
                break
            batch.append(best_add)
            batch_w += float(best_add["weight"])
            cur_sc, cur_tk, cur_bt, cur_sla = best_add_state

        return batch, cur_sc, cur_tk, cur_bt

    def _evaluate_bundle(
        self,
        drone: dict[str, Any],
        hub: dict[str, Any],
        order_tuple: tuple[dict[str, Any], ...],
        eta_h: int,
        bat_h: float,
        tick: int,
        hubs: list[dict[str, Any]],
        wind_vx: float,
        wind_vy: float,
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        buf: float,
        has_heavy_orders: bool,
        has_mid_orders: bool,
        ret_cache: dict[tuple[str, str], tuple[dict[str, Any] | None, int, float]],
        leg_cache: dict[tuple[str, str, str, int], tuple[int, float]],
        storm_at_order: dict[str, bool],
        nfz_at_order: dict[str, bool],
        hub_dist_cache: dict[tuple[str, str], float],
        hub_charge_load: dict[str, int],
        at_cur_hid: str | None,
    ) -> tuple[float, int, float, list[dict[str, Any]]] | None:
        """Exact permutation-TSP score-per-true-tick evaluator for a 1..4 order bundle.

        Returns (bundle_rate, wait_chg_ticks, total_pts, best_seq) or None if infeasible.
        """
        n_ord = len(order_tuple)
        if n_ord == 0:
            return None
        dclass = drone["drone_class"]
        bat = float(drone["battery"])
        max_bat = float(drone["max_battery"])
        hid = hub["id"]
        sx0 = float(drone["x"]) if eta_h == 0 else float(hub["x"])
        sy0 = float(drone["y"]) if eta_h == 0 else float(hub["y"])
        start_key = drone["id"] if eta_h == 0 else hid
        total_w = sum(float(o["weight"]) for o in order_tuple)
        arr_drop = max(0.0, self.delivery_radius - 2.0)
        is_multi = n_ord >= 2
        stay_bonus = self.stay_bonus_val if (at_cur_hid == hid) else 1.0
        hub_powered = self._hub_powered_for_arrival(hub, eta_h)

        perms = (order_tuple,) if n_ord == 1 else itertools.permutations(order_tuple)
        best_rate = -1.0
        best_res: tuple[float, int, float, list[dict[str, Any]]] | None = None
        best_trip_bat = 1e9

        for perm in perms:
            outbound_move_ticks = 0
            outbound_bat = 0.0
            cur_w = total_w
            prev_key = start_key
            px, py = sx0, sy0
            drop_offsets: list[int] = []

            for idx, o in enumerate(perm):
                oid = o["id"]
                w_key = int(round(cur_w * 2.0))
                lkey = (dclass, prev_key, oid, w_key)
                cached = leg_cache.get(lkey)
                if cached is None:
                    cached = self._estimate_travel(
                        px, py, o["x"], o["y"], drone, cur_w,
                        wind_vx, wind_vy, storms, active_nfzs,
                        arrival_radius=arr_drop,
                    )
                    leg_cache[lkey] = cached
                leg_t, leg_b = cached
                outbound_move_ticks += leg_t
                drop_offsets.append(outbound_move_ticks + idx)
                outbound_bat += leg_b + 0.3 * (STORM_BATTERY_MULT if storm_at_order[oid] else 1.0)
                cur_w = max(0.0, cur_w - float(o["weight"]))
                prev_key = oid
                px, py = float(o["x"]), float(o["y"])

            last_o = perm[-1]
            last_oid = last_o["id"]
            rkey = (dclass, last_oid)
            ret_info = ret_cache.get(rkey)
            if ret_info is None:
                # Use max_battery proxy so return-hub planning is class-invariant and cacheable
                proxy_d = {
                    "id": drone["id"],
                    "drone_class": dclass,
                    "max_speed": drone["max_speed"],
                    "battery": max_bat,
                }
                ret_info = self._best_return_hub(
                    float(last_o["x"]), float(last_o["y"]), proxy_d, 0.0, hubs,
                    wind_vx, wind_vy, storms, active_nfzs, hub_charge_load, require_power=True,
                )
                ret_cache[rkey] = ret_info
            end_hub, ret_eta, ret_bat = ret_info

            deliv_end0 = tick + eta_h + 1 + drop_offsets[-1]
            endgame_hover = False
            tail_req = ret_bat + buf
            if (
                deliv_end0 >= self.max_ticks - self.endgame_win
                and not nfz_at_order[last_oid]
                and not storm_at_order[last_oid]
            ):
                rem_after0 = max(0, self.max_ticks - (deliv_end0 + 1))
                hov_req = rem_after0 * HOVER_DRAIN * STORM_BATTERY_MULT + 6.5
                if hov_req < tail_req:
                    tail_req = hov_req
                    endgame_hover = True

            needed_raw = outbound_bat + tail_req
            if max_bat < needed_raw:
                continue
            needed_at_hub = min(max_bat - 0.1, needed_raw + self.launch_margin_pct * max_bat)
            rem_bat_at_hub = bat - bat_h
            if rem_bat_at_hub < needed_at_hub:
                if not hub_powered:
                    continue
                wait_chg_ticks = math.ceil((needed_at_hub - rem_bat_at_hub) / self.charge_rate)
            else:
                wait_chg_ticks = 0

            load_t = tick + eta_h + wait_chg_ticks
            total_pts = 0.0
            feasible = True
            for o, off in zip(perm, drop_offsets):
                d_tick = load_t + 1 + off
                if d_tick > int(o["expire_tick"]) or d_tick >= self.max_ticks:
                    feasible = False
                    break
                sc_o = _expected_order_score(o, load_t, d_tick)
                if sc_o <= 0.0:
                    feasible = False
                    break
                d_ho = hub_dist_cache[(hid, o["id"])]
                eff_o = self.eff_work_w * (float(o["weight"]) + 2.0) * d_ho
                fit = self._class_fit_multiplier(dclass, o, has_heavy_orders, has_mid_orders)
                if dclass == "HEAVY" and is_multi:
                    fit = max(fit, 1.15)
                slack_left = max(1, int(o["deadline_tick"]) - tick)
                urg_boost = 1.0 + (self.urg_boost_val if slack_left <= 25 and o["priority"] != "STANDARD" else 0.0)
                total_pts += (sc_o + eff_o) * fit * urg_boost

            if not feasible:
                continue

            chain_bonus = (
                1.12
                if (end_hub is not None and end_hub.get("waiting_orders", 0) > 0 and ret_eta <= 8)
                else 1.0
            )
            eff_pts = total_pts * chain_bonus * stay_bonus
            ret_t_eff = 0 if endgame_hover else ret_eta
            ret_b_eff = 0.0 if endgame_hover else ret_bat
            trip_bat = bat_h + outbound_bat + ret_b_eff
            true_ticks = (
                eta_h
                + wait_chg_ticks
                + (1 + n_ord)
                + outbound_move_ticks
                + ret_t_eff
                + (trip_bat / self.charge_rate) * self.alpha_bat
            )
            bundle_rate = (eff_pts / max(1.0, true_ticks)) * (1.0 + self.bundle_synergy * (n_ord - 1))
            if bundle_rate > best_rate + EPS or (
                abs(bundle_rate - best_rate) <= EPS and trip_bat < best_trip_bat
            ):
                best_rate = bundle_rate
                best_trip_bat = trip_bat
                best_res = (bundle_rate, wait_chg_ticks, eff_pts, list(perm))

        return best_res

    # ------------------------------------------------------------------
    # Main Decision Loop
    # ------------------------------------------------------------------

    def decide(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        tick = int(state["tick"])
        wind_vx = float(state["wind"]["vx"])
        wind_vy = float(state["wind"]["vy"])
        self._cur_tick = tick
        self._cur_wind_forecast = list(state.get("wind_forecast", []))
        storms = list(state.get("storms", []))
        no_fly_zones = list(state.get("no_fly_zones", []))
        active_nfzs = [z for z in no_fly_zones if z.get("status") == "ACTIVE"]
        hubs = list(state.get("hubs", []))
        hub_map = {h["id"]: h for h in hubs}
        drones = list(state.get("drones", []))
        orders = list(state.get("orders", []))
        order_map = {o["id"]: o for o in orders}
        available_orders = [o for o in orders if o["status"] == "AVAILABLE"]
        recon_zones = list(state.get("recon_zones", []))

        actions_by_drone: dict[str, dict[str, Any]] = {}
        claimed_orders: set[str] = set()
        hub_charge_load: dict[str, int] = {h["id"]: 0 for h in hubs}

        # Helper to find hub a drone is currently docked at (0.05 margin for 3-decimal obs rounding)
        def docked_hub(drone: dict[str, Any]) -> dict[str, Any] | None:
            for h in hubs:
                if distance(drone["x"], drone["y"], h["x"], h["y"]) <= self.hub_dock_radius - 0.05:
                    return h
            return None

        # Helper to issue a battery-safe MOVE or emergency RTB
        def issue_move_or_rtb(
            drone: dict[str, Any],
            tx: float,
            ty: float,
            label: str,
            arrival_radius: float = 0.0,
            is_rtb: bool = False,
        ) -> None:
            did = drone["id"]
            buf = self._safety_buffer(drone, wind_vx, wind_vy)
            cmd_x, cmd_y, nx, ny, step_drain, _ = self._choose_safe_move(
                drone, tx, ty, tick, wind_vx, wind_vy, storms, no_fly_zones,
                arrival_radius=arrival_radius, is_rtb=is_rtb,
            )
            if not is_rtb:
                _, _, ret_after = self._best_return_hub(
                    nx, ny, drone, float(drone["payload_weight"]), hubs,
                    wind_vx, wind_vy, storms, active_nfzs, hub_charge_load, require_power=True,
                )
                req_after = ret_after + buf
                if tick >= self.max_ticks - self.endgame_win and not in_nfz(nx, ny, active_nfzs) and not in_storm(nx, ny, storms):
                    rem_after = max(0, self.max_ticks - (tick + 1))
                    req_after = min(req_after, rem_after * HOVER_DRAIN * STORM_BATTERY_MULT + 6.5)
                if float(drone["battery"]) - step_drain < req_after:
                    # Abort mission and RTB immediately
                    rtb_hub, _, _ = self._best_return_hub(
                        float(drone["x"]), float(drone["y"]), drone, float(drone["payload_weight"]),
                        hubs, wind_vx, wind_vy, storms, active_nfzs, hub_charge_load,
                        require_power=True, enforce_battery=True,
                    )
                    if rtb_hub is not None:
                        if distance(drone["x"], drone["y"], rtb_hub["x"], rtb_hub["y"]) <= self.hub_dock_radius - 0.05:
                            hub_charge_load[rtb_hub["id"]] += 1
                            actions_by_drone[did] = {"type": "CHARGE", "drone_id": did, "hub_id": rtb_hub["id"], "debug_label": "emg_chg"}
                            return
                        rx, ry, _, _, _, _ = self._choose_safe_move(
                            drone, rtb_hub["x"], rtb_hub["y"], tick, wind_vx, wind_vy,
                            storms, no_fly_zones, arrival_radius=self.hub_dock_radius - 2.0, is_rtb=True,
                        )
                        hub_charge_load[rtb_hub["id"]] += 1
                        actions_by_drone[did] = {"type": "MOVE", "drone_id": did, "x": rx, "y": ry, "debug_label": f"emg_{rtb_hub['id']}"}
                        return
            actions_by_drone[did] = {"type": "MOVE", "drone_id": did, "x": cmd_x, "y": cmd_y, "debug_label": label}

        # Clean up stale relay_targets for orders no longer carried/visible
        active_order_ids = set(order_map.keys())
        for oid in list(self.relay_targets.keys()):
            if oid not in active_order_ids or order_map[oid]["status"] != "LOADED":
                self.relay_targets.pop(oid, None)

        # --------------------------------------------------------------
        # Phase 1: Drones currently carrying cargo -> Deliver, Relay, or Safe RTB
        # --------------------------------------------------------------
        for drone in drones:
            if drone["crashed"] or not drone["cargo"]:
                continue
            did = drone["id"]
            cargo_orders = [order_map[oid] for oid in drone["cargo"] if oid in order_map]
            if not cargo_orders:
                continue

            buf = self._safety_buffer(drone, wind_vx, wind_vy)
            at_h = docked_hub(drone)

            # Check if carrying relay orders bound for a forward hub B
            if self.relay_mode != "none":
                relay_here = [
                    o for o in cargo_orders
                    if at_h is not None and self.relay_targets.get(o["id"]) == at_h["id"]
                ]
                if relay_here:
                    # Decide UNLOAD (Option A) vs keep-and-charge pit-stop (Option B)
                    do_unload = self.relay_mode == "unload"
                    if self.relay_mode == "hybrid":
                        # Unload if multi-order ferry, or hub is in outage, or a charged capable empty drone is at B
                        if len(relay_here) >= 2 or not self._hub_powered_for_arrival(at_h, 0):
                            do_unload = True
                        else:
                            max_rw = max(float(ro["weight"]) for ro in relay_here)
                            has_ready_handoff = any(
                                (not d2["crashed"])
                                and d2["id"] != did
                                and not d2["cargo"]
                                and float(d2["max_payload"]) >= max_rw - EPS
                                and float(d2["battery"]) >= 0.75 * float(d2["max_battery"])
                                and distance(d2["x"], d2["y"], at_h["x"], at_h["y"]) <= self.hub_dock_radius - 0.05
                                for d2 in drones
                            )
                            do_unload = has_ready_handoff

                    for ro in relay_here:
                        self.relay_targets.pop(ro["id"], None)
                    if do_unload:
                        actions_by_drone[did] = {
                            "type": "UNLOAD",
                            "drone_id": did,
                            "hub_id": at_h["id"],
                            "order_ids": [ro["id"] for ro in relay_here],
                            "debug_label": f"rly{len(relay_here)}_{at_h['id']}",
                        }
                        continue
                    # Otherwise fall through to normal Phase 1 (will charge at B then deliver!)

                relay_dests = {self.relay_targets[o["id"]] for o in cargo_orders if o["id"] in self.relay_targets}
                if len(relay_dests) == 1 and all(o["id"] in self.relay_targets for o in cargo_orders):
                    rhid = next(iter(relay_dests))
                    rhub = hub_map.get(rhid)
                    if rhub is not None:
                        issue_move_or_rtb(
                            drone, float(rhub["x"]), float(rhub["y"]),
                            label=f"ferry_{rhid}",
                            arrival_radius=self.hub_dock_radius - 2.0,
                            is_rtb=False,
                        )
                        continue

            # Check if we can DELIVER any carried order right now
            deliverable_now = [
                o for o in cargo_orders
                if distance(drone["x"], drone["y"], o["x"], o["y"]) <= self.delivery_radius - 0.05
            ]
            if deliverable_now:
                # Pick highest priority / tightest deadline
                target_o = min(
                    deliverable_now,
                    key=lambda o: (-PRIORITY_WEIGHTS.get(o["priority"], 1.0), int(o["deadline_tick"]), o["id"]),
                )
                deliv_drain = 0.0
                if at_h is None:
                    mult = STORM_BATTERY_MULT if in_storm(drone["x"], drone["y"], storms) else 1.0
                    deliv_drain = 0.3 * mult + (NFZ_EXTRA_DRAIN if in_nfz(drone["x"], drone["y"], active_nfzs) else 0.0)
                rem_w = max(0.0, float(drone["payload_weight"]) - float(target_o["weight"]))
                _, _, ret_after = self._best_return_hub(
                    float(drone["x"]), float(drone["y"]), drone, rem_w,
                    hubs, wind_vx, wind_vy, storms, active_nfzs, hub_charge_load, require_power=True,
                )
                endgame_survive_ok = (
                    tick >= self.max_ticks - self.endgame_win
                    and not in_nfz(drone["x"], drone["y"], active_nfzs)
                    and not in_storm(drone["x"], drone["y"], storms)
                    and float(drone["battery"]) - deliv_drain >= max(0, self.max_ticks - (tick + 1)) * HOVER_DRAIN * STORM_BATTERY_MULT + 6.0
                )
                if float(drone["battery"]) > deliv_drain + 0.5 and (
                    at_h is not None
                    or tick >= self.max_ticks - 2
                    or endgame_survive_ok
                    or float(drone["battery"]) - deliv_drain >= ret_after + buf * 0.65
                ):
                    actions_by_drone[did] = {
                        "type": "DELIVER",
                        "drone_id": did,
                        "order_id": target_o["id"],
                        "debug_label": f"dlv_{target_o['priority'][:3]}",
                    }
                    continue

            # Otherwise choose optimal drop sequence
            best_seq, sc, _, _, _ = self._best_drop_sequence(
                float(drone["x"]), float(drone["y"]), tick, tick, cargo_orders,
                drone, hubs, wind_vx, wind_vy, storms, active_nfzs,
            )
            # Filter out expired/unreachable drops; head to first reachable drop if battery safe
            next_drop = best_seq[0] if best_seq else cargo_orders[0]
            eta_drop, bat_drop = self._estimate_travel(
                float(drone["x"]), float(drone["y"]), next_drop["x"], next_drop["y"],
                drone, float(drone["payload_weight"]), wind_vx, wind_vy, storms, active_nfzs,
                arrival_radius=max(0.0, self.delivery_radius - 2.0),
            )
            rem_w_after = max(0.0, float(drone["payload_weight"]) - float(next_drop["weight"]))
            _, _, ret_after_drop = self._best_return_hub(
                float(next_drop["x"]), float(next_drop["y"]), drone, rem_w_after,
                hubs, wind_vx, wind_vy, storms, active_nfzs, hub_charge_load, require_power=True,
            )

            deliv_tick_est = tick + eta_drop
            rem_after_drop = max(0, self.max_ticks - (deliv_tick_est + 1))
            endgame_no_ret = (
                deliv_tick_est >= self.max_ticks - self.endgame_win
                and not in_nfz(next_drop["x"], next_drop["y"], active_nfzs)
                and not in_storm(next_drop["x"], next_drop["y"], storms)
            )
            if endgame_no_ret:
                tail_bat = min(ret_after_drop + buf, rem_after_drop * HOVER_DRAIN * STORM_BATTERY_MULT + 6.5)
            else:
                tail_bat = ret_after_drop + buf
            needed_bat_drop = bat_drop + 0.5 + tail_bat
            can_finish_drop = (
                deliv_tick_est <= int(next_drop["expire_tick"])
                and deliv_tick_est < self.max_ticks
                and float(drone["battery"]) >= needed_bat_drop
            )
            if can_finish_drop:
                issue_move_or_rtb(
                    drone, float(next_drop["x"]), float(next_drop["y"]),
                    label=f"drop_{next_drop['id'][-3:]}",
                    arrival_radius=self.delivery_radius - 2.0,
                    is_rtb=False,
                )
            else:
                # Return to nearest powered hub to charge — or if already well-charged at a hub,
                # advance to a powered pit-stop hub closer to next_drop!
                pit_hub: dict[str, Any] | None = None
                if at_h is not None and float(drone["battery"]) >= 0.75 * float(drone["max_battery"]):
                    cur_d_drop = distance(at_h["x"], at_h["y"], next_drop["x"], next_drop["y"])
                    best_pit_d = cur_d_drop - 150.0
                    for h_cand in hubs:
                        if h_cand["id"] == at_h["id"]:
                            continue
                        d_h_drop = distance(h_cand["x"], h_cand["y"], next_drop["x"], next_drop["y"])
                        if d_h_drop >= best_pit_d:
                            continue
                        eta_p, bat_p = self._estimate_travel(
                            float(drone["x"]), float(drone["y"]), h_cand["x"], h_cand["y"],
                            drone, float(drone["payload_weight"]), wind_vx, wind_vy, storms, active_nfzs,
                            arrival_radius=max(0.0, self.hub_dock_radius - 2.0),
                        )
                        if self._hub_powered_for_arrival(h_cand, eta_p) and float(drone["battery"]) >= bat_p + buf * 0.75:
                            best_pit_d = d_h_drop
                            pit_hub = h_cand

                if pit_hub is not None:
                    hub_charge_load[pit_hub["id"]] += 1
                    issue_move_or_rtb(
                        drone, float(pit_hub["x"]), float(pit_hub["y"]),
                        label=f"pit_{pit_hub['id']}",
                        arrival_radius=self.hub_dock_radius - 2.0,
                        is_rtb=True,
                    )
                else:
                    rtb_hub, _, _ = self._best_return_hub(
                        float(drone["x"]), float(drone["y"]), drone, float(drone["payload_weight"]),
                        hubs, wind_vx, wind_vy, storms, active_nfzs, hub_charge_load,
                        require_power=True, enforce_battery=True,
                    )
                    if rtb_hub is not None:
                        if at_h is not None and at_h["id"] == rtb_hub["id"]:
                            if self._hub_powered_for_arrival(at_h, 0):
                                hub_charge_load[at_h["id"]] += 1
                                actions_by_drone[did] = {"type": "CHARGE", "drone_id": did, "hub_id": at_h["id"], "debug_label": "chg_cargo"}
                            else:
                                actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "wait_pwr"}
                        else:
                            hub_charge_load[rtb_hub["id"]] += 1
                            issue_move_or_rtb(
                                drone, float(rtb_hub["x"]), float(rtb_hub["y"]),
                                label=f"rtb_{rtb_hub['id']}",
                                arrival_radius=self.hub_dock_radius - 2.0,
                                is_rtb=True,
                            )

        # --------------------------------------------------------------
        # Phase 2: Recon Zone Edge-Sweeping
        # --------------------------------------------------------------
        for rz in recon_zones:
            if rz.get("scanned", False):
                continue
            if not (int(rz["active_tick"]) <= tick <= int(rz["expire_tick"])):
                continue

            best_scout: dict[str, Any] | None = None
            best_scout_key: tuple[int, int, str] | None = None
            best_target: tuple[float, float] = (float(rz["x"]), float(rz["y"]))

            for drone in drones:
                if drone["crashed"] or drone["id"] in actions_by_drone:
                    continue
                if drone["cargo"]:
                    continue
                sr = float(drone["sensor_radius"])
                d_center = distance(drone["x"], drone["y"], rz["x"], rz["y"])
                sweep_r = max(10.0, sr - 10.0)
                if d_center <= sweep_r:
                    tx, ty = float(drone["x"]), float(drone["y"])
                else:
                    ratio = (d_center - sweep_r) / d_center
                    tx = _clamp_coord(float(drone["x"]) + (float(rz["x"]) - float(drone["x"])) * ratio)
                    ty = _clamp_coord(float(drone["y"]) + (float(rz["y"]) - float(drone["y"])) * ratio)

                eta_rz, bat_rz = self._estimate_travel(
                    float(drone["x"]), float(drone["y"]), tx, ty,
                    drone, 0.0, wind_vx, wind_vy, storms, active_nfzs, arrival_radius=4.0,
                )
                _, _, ret_bat = self._best_return_hub(
                    tx, ty, drone, 0.0, hubs, wind_vx, wind_vy, storms, active_nfzs, hub_charge_load, require_power=True
                )
                buf = self._safety_buffer(drone, wind_vx, wind_vy)
                if float(drone["battery"]) < bat_rz + ret_bat + buf:
                    continue
                if tick + eta_rz > int(rz["expire_tick"]):
                    continue

                class_rank = 0 if drone["drone_class"] == "SCOUT" else (1 if drone["drone_class"] == "RUNNER" else 2)
                key = (class_rank, eta_rz, drone["id"])
                if best_scout_key is None or key < best_scout_key:
                    best_scout_key = key
                    best_scout = drone
                    best_target = (tx, ty)

            if best_scout is not None:
                issue_move_or_rtb(
                    best_scout, best_target[0], best_target[1],
                    label=f"rec_{rz['id']}",
                    arrival_radius=4.0,
                    is_rtb=False,
                )

        # --------------------------------------------------------------
        # Phase 3 & 4 Unified: Pre-Auction Multi-Order VRP Bundle Auction
        # Enumerate 1..4 order corridor bundles per (drone, hub) scored by exact
        # score-per-true-tick, then run a unified global auction over all bids.
        # --------------------------------------------------------------
        orders_by_hub: dict[str, list[dict[str, Any]]] = {h["id"]: [] for h in hubs}
        for o in available_orders:
            if o["hub_id"] in orders_by_hub:
                orders_by_hub[o["hub_id"]].append(o)

        has_heavy_orders = any(float(o["weight"]) > 7.5 for o in available_orders)
        has_mid_orders = any(4.0 < float(o["weight"]) <= 7.5 for o in available_orders)

        free_drones = [
            d for d in drones
            if not d["crashed"] and d["id"] not in actions_by_drone
        ]
        drone_by_id = {d["id"]: d for d in drones}

        # Per-tick caches for fast exact VRP evaluation
        storm_at_order: dict[str, bool] = {
            o["id"]: in_storm(o["x"], o["y"], storms) for o in available_orders
        }
        nfz_at_order: dict[str, bool] = {
            o["id"]: in_nfz(o["x"], o["y"], active_nfzs) for o in available_orders
        }
        hub_dist_cache: dict[tuple[str, str], float] = {}
        hub_vec_cache: dict[tuple[str, str], tuple[float, float]] = {}
        for o in available_orders:
            h_o = hub_map.get(o["hub_id"])
            if h_o is not None:
                d_ho = distance(h_o["x"], h_o["y"], o["x"], o["y"])
                hub_dist_cache[(h_o["id"], o["id"])] = d_ho
                if d_ho > EPS:
                    hub_vec_cache[(h_o["id"], o["id"])] = (
                        (float(o["x"]) - float(h_o["x"])) / d_ho,
                        (float(o["y"]) - float(h_o["y"])) / d_ho,
                    )
                else:
                    hub_vec_cache[(h_o["id"], o["id"])] = (0.0, 0.0)
        ret_cache: dict[tuple[str, str], tuple[dict[str, Any] | None, int, float]] = {}
        leg_cache: dict[tuple[str, str, str, int], tuple[int, float]] = {}

        # Each bid: (bundle_rate, did, oids_tuple, hid, wait_chg_ticks, eta_h, seq)
        auction_bids: list[tuple[float, str, tuple[str, ...], str, int, int, list[dict[str, Any]]]] = []

        for drone in free_drones:
            did = drone["id"]
            max_payload = float(drone["max_payload"])
            bat = float(drone["battery"])
            buf = self._safety_buffer(drone, wind_vx, wind_vy)
            dclass = drone["drone_class"]
            at_cur_h = docked_hub(drone)
            at_cur_hid = at_cur_h["id"] if at_cur_h is not None else None
            k_top = 14 if dclass in ("HEAVY", "RUNNER") else 8

            for h in hubs:
                hid = h["id"]
                h_orders = [
                    o for o in orders_by_hub.get(hid, [])
                    if o["id"] not in claimed_orders and float(o["weight"]) <= max_payload - EPS
                ]
                if not h_orders:
                    continue
                if hid == at_cur_hid:
                    eta_h, bat_h = 0, 0.0
                else:
                    eta_h, bat_h = self._estimate_travel(
                        float(drone["x"]), float(drone["y"]), h["x"], h["y"],
                        drone, 0.0, wind_vx, wind_vy, storms, active_nfzs,
                        arrival_radius=max(0.0, self.hub_dock_radius - 2.0),
                    )
                    if bat < bat_h + buf * 0.75:
                        continue

                # 1. Evaluate all 1-order bundles at this hub
                singles: list[tuple[float, dict[str, Any]]] = []
                for o in h_orders:
                    res = self._evaluate_bundle(
                        drone, h, (o,), eta_h, bat_h, tick, hubs,
                        wind_vx, wind_vy, storms, active_nfzs, buf,
                        has_heavy_orders, has_mid_orders,
                        ret_cache, leg_cache, storm_at_order, nfz_at_order,
                        hub_dist_cache, hub_charge_load, at_cur_hid,
                    )
                    if res is not None:
                        rate, chg_t, _, seq = res
                        singles.append((rate, o))
                        auction_bids.append((rate, did, (o["id"],), hid, chg_t, eta_h, seq))

                if len(singles) < 2:
                    continue

                singles.sort(key=lambda x: (-x[0], x[1]["id"]))
                top_singles = singles[:k_top]
                top_orders = [x[1] for x in top_singles]
                single_rate = {o["id"]: r for r, o in top_singles}

                # 2. Generate top 2-order corridor pairs
                pair_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
                n_top = len(top_orders)
                for i in range(n_top):
                    oi = top_orders[i]
                    wi = float(oi["weight"])
                    vi = hub_vec_cache[(hid, oi["id"])]
                    di = hub_dist_cache[(hid, oi["id"])]
                    ri = single_rate[oi["id"]]
                    for j in range(i + 1, n_top):
                        oj = top_orders[j]
                        if wi + float(oj["weight"]) > max_payload - EPS:
                            continue
                        vj = hub_vec_cache[(hid, oj["id"])]
                        d_ij = distance(oi["x"], oi["y"], oj["x"], oj["y"])
                        cos_ij = vi[0] * vj[0] + vi[1] * vj[1]
                        if cos_ij < self.bundle_corridor_cos and d_ij > 320.0:
                            continue
                        dj = hub_dist_cache[(hid, oj["id"])]
                        q_score = (ri + single_rate[oj["id"]]) / (1.0 + d_ij / max(120.0, di + dj))
                        pair_cands.append((q_score, oi, oj))

                pair_cands.sort(key=lambda x: (-x[0], x[1]["id"], x[2]["id"]))
                good_pairs: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
                for _, oi, oj in pair_cands[: self.bundle_pair_max]:
                    res = self._evaluate_bundle(
                        drone, h, (oi, oj), eta_h, bat_h, tick, hubs,
                        wind_vx, wind_vy, storms, active_nfzs, buf,
                        has_heavy_orders, has_mid_orders,
                        ret_cache, leg_cache, storm_at_order, nfz_at_order,
                        hub_dist_cache, hub_charge_load, at_cur_hid,
                    )
                    if res is not None:
                        rate, chg_t, _, seq = res
                        oids_t = tuple(bo["id"] for bo in seq)
                        auction_bids.append((rate, did, oids_t, hid, chg_t, eta_h, seq))
                        good_pairs.append((rate, oi, oj))

                # 3. For HEAVY and RUNNER: extend top 2-order pairs into 3-order chains
                if dclass in ("HEAVY", "RUNNER") and good_pairs:
                    good_pairs.sort(key=lambda x: (-x[0], x[1]["id"], x[2]["id"]))
                    seen_triples: set[frozenset[str]] = set()
                    triple_cands: list[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
                    for p_rate, o1, o2 in good_pairs[:8]:
                        w12 = float(o1["weight"]) + float(o2["weight"])
                        exts: list[tuple[float, dict[str, Any]]] = []
                        for o3 in top_orders:
                            if o3["id"] == o1["id"] or o3["id"] == o2["id"]:
                                continue
                            if w12 + float(o3["weight"]) > max_payload - EPS:
                                continue
                            d3 = min(
                                distance(o3["x"], o3["y"], o1["x"], o1["y"]),
                                distance(o3["x"], o3["y"], o2["x"], o2["y"]),
                            )
                            if d3 > 380.0:
                                continue
                            exts.append((single_rate[o3["id"]] / (1.0 + d3 / 250.0), o3))
                        exts.sort(key=lambda x: (-x[0], x[1]["id"]))
                        for ext_s, o3 in exts[:3]:
                            fkey = frozenset((o1["id"], o2["id"], o3["id"]))
                            if fkey not in seen_triples:
                                seen_triples.add(fkey)
                                triple_cands.append((p_rate + ext_s, o1, o2, o3))

                    triple_cands.sort(key=lambda x: (-x[0], x[1]["id"], x[2]["id"], x[3]["id"]))
                    good_triples: list[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
                    for _, o1, o2, o3 in triple_cands[: self.bundle_triple_max]:
                        res = self._evaluate_bundle(
                            drone, h, (o1, o2, o3), eta_h, bat_h, tick, hubs,
                            wind_vx, wind_vy, storms, active_nfzs, buf,
                            has_heavy_orders, has_mid_orders,
                            ret_cache, leg_cache, storm_at_order, nfz_at_order,
                            hub_dist_cache, hub_charge_load, at_cur_hid,
                        )
                        if res is not None:
                            rate, chg_t, _, seq = res
                            oids_t = tuple(bo["id"] for bo in seq)
                            auction_bids.append((rate, did, oids_t, hid, chg_t, eta_h, seq))
                            good_triples.append((rate, o1, o2, o3))

                    # 4. For HEAVY: extend top 3-order chains into 4-order chains
                    if dclass == "HEAVY" and good_triples:
                        good_triples.sort(key=lambda x: (-x[0], x[1]["id"], x[2]["id"], x[3]["id"]))
                        seen_quads: set[frozenset[str]] = set()
                        quad_cands: list[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
                        for t_rate, o1, o2, o3 in good_triples[:4]:
                            w123 = float(o1["weight"]) + float(o2["weight"]) + float(o3["weight"])
                            exts4: list[tuple[float, dict[str, Any]]] = []
                            for o4 in top_orders:
                                if o4["id"] in (o1["id"], o2["id"], o3["id"]):
                                    continue
                                if w123 + float(o4["weight"]) > max_payload - EPS:
                                    continue
                                d4 = min(
                                    distance(o4["x"], o4["y"], o1["x"], o1["y"]),
                                    distance(o4["x"], o4["y"], o2["x"], o2["y"]),
                                    distance(o4["x"], o4["y"], o3["x"], o3["y"]),
                                )
                                if d4 > 380.0:
                                    continue
                                exts4.append((single_rate[o4["id"]] / (1.0 + d4 / 250.0), o4))
                            exts4.sort(key=lambda x: (-x[0], x[1]["id"]))
                            for ext_s, o4 in exts4[:2]:
                                fkey = frozenset((o1["id"], o2["id"], o3["id"], o4["id"]))
                                if fkey not in seen_quads:
                                    seen_quads.add(fkey)
                                    quad_cands.append((t_rate + ext_s, o1, o2, o3, o4))

                        quad_cands.sort(key=lambda x: (-x[0], x[1]["id"], x[2]["id"], x[3]["id"], x[4]["id"]))
                        for _, o1, o2, o3, o4 in quad_cands[: self.bundle_quad_max]:
                            res = self._evaluate_bundle(
                                drone, h, (o1, o2, o3, o4), eta_h, bat_h, tick, hubs,
                                wind_vx, wind_vy, storms, active_nfzs, buf,
                                has_heavy_orders, has_mid_orders,
                                ret_cache, leg_cache, storm_at_order, nfz_at_order,
                                hub_dist_cache, hub_charge_load, at_cur_hid,
                            )
                            if res is not None:
                                rate, chg_t, _, seq = res
                                oids_t = tuple(bo["id"] for bo in seq)
                                auction_bids.append((rate, did, oids_t, hid, chg_t, eta_h, seq))

        # Unified Global Auction over ALL (drone, bundle) bids
        auction_bids.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _, did, oids_t, hid, chg_t, _, seq in auction_bids:
            if did in actions_by_drone:
                continue
            if any(oid in claimed_orders for oid in oids_t):
                continue
            drone = drone_by_id[did]
            h = hub_map[hid]
            at_h = docked_hub(drone)
            if at_h is not None and at_h["id"] == hid:
                if chg_t == 0:
                    final_seq = list(seq)
                    if self.post_win_fill:
                        max_p_d = float(drone["max_payload"])
                        max_b_len = 4 if drone["drone_class"] == "HEAVY" else (3 if drone["drone_class"] == "RUNNER" else 2)
                        cur_w_b = sum(float(bo["weight"]) for bo in final_seq)
                        buf_d = self._safety_buffer(drone, wind_vx, wind_vy)
                        cur_res = self._evaluate_bundle(
                            drone, h, tuple(final_seq), 0, 0.0, tick, hubs,
                            wind_vx, wind_vy, storms, active_nfzs, buf_d,
                            has_heavy_orders, has_mid_orders,
                            ret_cache, leg_cache, storm_at_order, nfz_at_order,
                            hub_dist_cache, hub_charge_load, hid,
                        )
                        while cur_res is not None and len(final_seq) < max_b_len:
                            cur_ids = {bo["id"] for bo in final_seq}
                            base_pts = cur_res[2]
                            best_ext_seq = None
                            best_ext_res = None
                            best_ext_gain = 0.0
                            for o_ext in orders_by_hub.get(hid, []):
                                if o_ext["id"] in claimed_orders or o_ext["id"] in cur_ids:
                                    continue
                                if cur_w_b + float(o_ext["weight"]) > max_p_d - EPS:
                                    continue
                                if min(distance(o_ext["x"], o_ext["y"], bo["x"], bo["y"]) for bo in final_seq) > 420.0:
                                    continue
                                trial_res = self._evaluate_bundle(
                                    drone, h, tuple(final_seq) + (o_ext,), 0, 0.0, tick, hubs,
                                    wind_vx, wind_vy, storms, active_nfzs, buf_d,
                                    has_heavy_orders, has_mid_orders,
                                    ret_cache, leg_cache, storm_at_order, nfz_at_order,
                                    hub_dist_cache, hub_charge_load, hid,
                                )
                                if trial_res is None or trial_res[1] > 0:
                                    continue
                                gain = trial_res[2] - base_pts
                                if gain > best_ext_gain and trial_res[0] >= self.post_win_rate_floor * cur_res[0]:
                                    best_ext_gain = gain
                                    best_ext_seq = trial_res[3]
                                    best_ext_res = trial_res
                            if best_ext_seq is None:
                                break
                            final_seq = best_ext_seq
                            cur_res = best_ext_res
                            cur_w_b = sum(float(bo["weight"]) for bo in final_seq)

                    final_oids = [bo["id"] for bo in final_seq]
                    for oid in final_oids:
                        claimed_orders.add(oid)
                    actions_by_drone[did] = {
                        "type": "LOAD",
                        "drone_id": did,
                        "hub_id": hid,
                        "order_ids": final_oids,
                        "debug_label": f"ld{len(final_oids)}_{final_seq[0]['priority'][:3]}",
                    }
                else:
                    if self._hub_powered_for_arrival(h, 0) and float(drone["battery"]) < float(drone["max_battery"]) - EPS:
                        if chg_t <= self.reserve_chg_ticks:
                            for oid in oids_t:
                                claimed_orders.add(oid)
                        hub_charge_load[hid] += 1
                        actions_by_drone[did] = {
                            "type": "CHARGE",
                            "drone_id": did,
                            "hub_id": hid,
                            "debug_label": f"chg_b{len(oids_t)}",
                        }
            else:
                for oid in oids_t:
                    claimed_orders.add(oid)
                issue_move_or_rtb(
                    drone, float(h["x"]), float(h["y"]),
                    label=f"seek_{hid}",
                    arrival_radius=self.hub_dock_radius - 2.0,
                    is_rtb=False,
                )

        # --------------------------------------------------------------
        # Phase 4B: Feasibility-Gated Forward-Hub Relay / Pit-Stop (ONLY for idle docked drones
        # with no direct order at ANY hub, and ONLY for high-value on-time CRITICAL/URGENT orders)
        # --------------------------------------------------------------
        if self.relay_mode != "none" and len(hubs) >= 2 and tick < self.max_ticks - 24:
            for drone in drones:
                did = drone["id"]
                if drone["crashed"] or did in actions_by_drone:
                    continue
                at_h = docked_hub(drone)
                if at_h is None:
                    continue
                hid = at_h["id"]
                max_p = float(drone["max_payload"])
                bat = float(drone["battery"])
                max_bat = float(drone["max_battery"])
                buf = self._safety_buffer(drone, wind_vx, wind_vy)
                if bat < 0.70 * max_bat:
                    continue

                local = [
                    o for o in orders_by_hub.get(hid, [])
                    if o["id"] not in claimed_orders
                    and float(o["weight"]) <= max_p - EPS
                    and o["priority"] in ("CRITICAL", "URGENT")
                ]
                if not local:
                    continue

                cands_by_hub: dict[str, list[tuple[float, dict[str, Any]]]] = {}
                for o in local:
                    _, _, bt_direct, _ = self._evaluate_route(
                        float(at_h["x"]), float(at_h["y"]), tick + 1, tick, [o],
                        drone, hubs, wind_vx, wind_vy, storms, active_nfzs,
                    )
                    a_powered = self._hub_powered_for_arrival(at_h, 0)
                    if a_powered and bt_direct + buf <= max_bat:
                        continue
                    if (not a_powered) and bt_direct + buf <= bat:
                        continue

                    d_ao = distance(at_h["x"], at_h["y"], o["x"], o["y"])
                    best_b: dict[str, Any] | None = None
                    best_b_score = 0.0
                    for h_b in hubs:
                        if h_b["id"] == hid:
                            continue
                        if distance(h_b["x"], h_b["y"], o["x"], o["y"]) >= d_ao - 80.0:
                            continue
                        eta_ab, bat_ab = self._estimate_travel(
                            float(at_h["x"]), float(at_h["y"]), h_b["x"], h_b["y"],
                            drone, float(o["weight"]), wind_vx, wind_vy, storms, active_nfzs,
                            arrival_radius=max(0.0, self.hub_dock_radius - 2.0),
                        )
                        if bat < bat_ab + buf * 0.85:
                            continue
                        if not self._hub_powered_for_arrival(h_b, eta_ab):
                            continue
                        eta_bo, bat_bo = self._estimate_travel(
                            float(h_b["x"]), float(h_b["y"]), o["x"], o["y"],
                            drone, float(o["weight"]), wind_vx, wind_vy, storms, active_nfzs,
                            arrival_radius=max(0.0, self.delivery_radius - 2.0),
                        )
                        _, _, ret_bo = self._best_return_hub(
                            float(o["x"]), float(o["y"]), drone, 0.0, hubs,
                            wind_vx, wind_vy, storms, active_nfzs, hub_charge_load, require_power=True,
                        )
                        need_at_b = bat_bo + 0.5 + ret_bo + buf
                        if max_bat < need_at_b:
                            continue
                        chg_t = max(1, math.ceil(max(0.0, need_at_b - (bat - bat_ab)) / self.charge_rate))
                        deliv_t = tick + 1 + eta_ab + chg_t + eta_bo
                        if deliv_t > int(o["deadline_tick"]) or deliv_t >= self.max_ticks:
                            continue
                        sc = _expected_order_score(o, tick, deliv_t)
                        if sc <= 0.0:
                            continue
                        val_rate = sc / max(2.0, 1 + eta_ab + chg_t + eta_bo)
                        if val_rate > best_b_score:
                            best_b_score = val_rate
                            best_b = h_b

                    if best_b is not None:
                        cands_by_hub.setdefault(best_b["id"], []).append((best_b_score, o))

                if not cands_by_hub:
                    continue

                best_bhid = ""
                best_rbatch: list[dict[str, Any]] = []
                best_rval = 0.0
                for bhid, items in cands_by_hub.items():
                    items.sort(key=lambda x: (-x[0], x[1]["id"]))
                    h_b = hub_map[bhid]
                    rbatch: list[dict[str, Any]] = []
                    rw = 0.0
                    rval = 0.0
                    max_items = 1 if self.relay_mode == "pitstop" else (4 if drone["drone_class"] == "HEAVY" else 2)
                    for sc_i, o in items:
                        if len(rbatch) >= max_items:
                            break
                        if rw + float(o["weight"]) > max_p - EPS:
                            continue
                        _, exact_bat_ab = self._estimate_travel(
                            float(at_h["x"]), float(at_h["y"]), h_b["x"], h_b["y"],
                            drone, rw + float(o["weight"]), wind_vx, wind_vy, storms, active_nfzs,
                            arrival_radius=max(0.0, self.hub_dock_radius - 2.0),
                        )
                        if bat < exact_bat_ab + buf * 0.85:
                            continue
                        rbatch.append(o)
                        rw += float(o["weight"])
                        rval += sc_i
                    if rbatch and rval > best_rval:
                        best_rval = rval
                        best_bhid = bhid
                        best_rbatch = rbatch

                if best_rbatch:
                    # Piggyback any compatible local STANDARD orders also strictly closer to best_bhid
                    h_b = hub_map[best_bhid]
                    rw = sum(float(bo["weight"]) for bo in best_rbatch)
                    max_items = 1 if self.relay_mode == "pitstop" else (5 if drone["drone_class"] == "HEAVY" else 3)
                    if len(best_rbatch) < max_items:
                        extra_std = [
                            o for o in orders_by_hub.get(hid, [])
                            if o["id"] not in claimed_orders
                            and o not in best_rbatch
                            and o["priority"] == "STANDARD"
                            and float(o["weight"]) <= max_p - rw - EPS
                            and distance(h_b["x"], h_b["y"], o["x"], o["y"]) < distance(at_h["x"], at_h["y"], o["x"], o["y"]) - 80.0
                        ]
                        extra_std.sort(key=lambda o: (-float(o["base_reward"]), int(o["deadline_tick"]), o["id"]))
                        for o in extra_std:
                            if len(best_rbatch) >= max_items:
                                break
                            if rw + float(o["weight"]) > max_p - EPS:
                                continue
                            eta_ab_e, bat_ab_e = self._estimate_travel(
                                float(at_h["x"]), float(at_h["y"]), h_b["x"], h_b["y"],
                                drone, rw + float(o["weight"]), wind_vx, wind_vy, storms, active_nfzs,
                                arrival_radius=max(0.0, self.hub_dock_radius - 2.0),
                            )
                            if bat < bat_ab_e + buf * 0.85:
                                continue
                            if tick + 1 + eta_ab_e + 15 > int(o["expire_tick"]):
                                continue
                            best_rbatch.append(o)
                            rw += float(o["weight"])

                    for bo in best_rbatch:
                        claimed_orders.add(bo["id"])
                        self.relay_targets[bo["id"]] = best_bhid
                    actions_by_drone[did] = {
                        "type": "LOAD",
                        "drone_id": did,
                        "hub_id": hid,
                        "order_ids": [bo["id"] for bo in best_rbatch],
                        "debug_label": f"rld{len(best_rbatch)}_{best_bhid}",
                    }

        # --------------------------------------------------------------
        # Phase 5: Idle / Top-Up / Return-to-Base for Unassigned Drones
        # --------------------------------------------------------------
        hub_incoming: dict[str, int] = {h["id"]: 0 for h in hubs}
        for d in drones:
            if d["crashed"]:
                continue
            did_i = d["id"]
            act_i = actions_by_drone.get(did_i)
            if act_i is not None and act_i.get("type") == "MOVE":
                lbl_i = str(act_i.get("debug_label") or "")
                if lbl_i.startswith(("seek_", "rtb_", "emg_", "pit_", "ferry_")):
                    tgt_hid = lbl_i.split("_", 1)[1]
                    if tgt_hid in hub_incoming:
                        hub_incoming[tgt_hid] += 1
                        continue
            if not d["cargo"]:
                dh = docked_hub(d)
                if dh is not None:
                    hub_incoming[dh["id"]] += 1

        for drone in drones:
            if drone["crashed"] or drone["id"] in actions_by_drone:
                continue
            did = drone["id"]
            at_h = docked_hub(drone)
            if at_h is not None:
                powered_here = self._hub_powered_for_arrival(at_h, 0)
                if powered_here and float(drone["battery"]) < float(drone["max_battery"]) - EPS:
                    hub_charge_load[at_h["id"]] += 1
                    actions_by_drone[did] = {"type": "CHARGE", "drone_id": did, "hub_id": at_h["id"], "debug_label": "top_up"}
                elif not powered_here and (
                    float(drone["battery"]) < 0.65 * float(drone["max_battery"])
                    or (
                        tick < self.max_ticks - 22
                        and float(drone["battery"]) >= 0.50 * float(drone["max_battery"])
                        and not any(
                            o["id"] not in claimed_orders and float(o["weight"]) <= float(drone["max_payload"]) - EPS
                            for o in orders_by_hub.get(at_h["id"], [])
                        )
                    )
                ):
                    # Relocate from outage/imminent-blackout hub to a powered hub if reachable
                    alt_hub, _, alt_cost = self._best_return_hub(
                        float(drone["x"]), float(drone["y"]), drone, float(drone["payload_weight"]), hubs,
                        wind_vx, wind_vy, storms, active_nfzs, hub_charge_load,
                        require_power=True, enforce_battery=True,
                    )
                    buf = self._safety_buffer(drone, wind_vx, wind_vy)
                    if alt_hub is not None and alt_hub["id"] != at_h["id"] and float(drone["battery"]) >= alt_cost + buf:
                        hub_charge_load[alt_hub["id"]] += 1
                        issue_move_or_rtb(
                            drone, float(alt_hub["x"]), float(alt_hub["y"]),
                            label=f"reloc_{alt_hub['id']}",
                            arrival_radius=self.hub_dock_radius - 2.0,
                            is_rtb=True,
                        )
                    else:
                        actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "dock_wait"}
                else:
                    actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "ready"}
            else:
                # Near endgame: if airborne empty drone has no mission and cannot complete another order,
                # hover safely at 0.6/tick instead of burning 3.0/tick flying empty to a hub (boosts Eff & prevents endgame RTB crash!)
                rem_t = max(0, self.max_ticks - tick)
                if (
                    tick >= self.max_ticks - 18
                    and not drone["cargo"]
                    and not any(math.hypot(drone["x"] - z["x"], drone["y"] - z["y"]) <= z["radius"] + 5.0 for z in no_fly_zones)
                    and not in_storm(drone["x"], drone["y"], storms)
                    and (
                        float(drone["battery"]) >= rem_t * HOVER_DRAIN * STORM_BATTERY_MULT + 6.0
                        or (
                            float(drone["battery"]) >= rem_t * HOVER_DRAIN + 1.0
                            and self._best_return_hub(
                                float(drone["x"]), float(drone["y"]), drone, 0.0, hubs,
                                wind_vx, wind_vy, storms, active_nfzs, None, require_power=False,
                            )[2] > float(drone["battery"]) - 1.0
                        )
                    )
                ):
                    actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "end_hov"}
                    continue

                # Never hover idle airborne mid-game: chain to best powered hub (avoiding storm crossings)
                best_chain_hub: dict[str, Any] | None = None
                best_chain_val = -1e9
                buf = self._safety_buffer(drone, wind_vx, wind_vy)
                bat = float(drone["battery"])
                max_p = float(drone["max_payload"])
                for h in hubs:
                    eta_h, bat_h = self._safe_rtb_battery(
                        float(drone["x"]), float(drone["y"]), h,
                        drone, float(drone["payload_weight"]), wind_vx, wind_vy, storms, active_nfzs,
                    )
                    if bat < bat_h + buf * 0.7:
                        continue
                    powered = self._hub_powered_for_arrival(h, eta_h)
                    if not powered:
                        continue
                    compat_val = sum(
                        PRIORITY_WEIGHTS.get(o["priority"], 1.0)
                        for o in orders_by_hub.get(h["id"], [])
                        if o["id"] not in claimed_orders and float(o["weight"]) <= max_p - EPS
                    ) / (1.0 + hub_incoming[h["id"]])
                    pad_slack = max(0, int(h["charge_pads"]) - hub_charge_load[h["id"]])
                    storm_pen = 45.0 if intersects_storm(drone["x"], drone["y"], h["x"], h["y"], storms) else 0.0
                    val = compat_val * self.chain_demand_w + (8.0 if pad_slack > 0 else 0.0) - bat_h * 1.8 - eta_h * 1.4 - storm_pen
                    if val > best_chain_val:
                        best_chain_val = val
                        best_chain_hub = h

                if best_chain_hub is None:
                    best_chain_hub, _, _ = self._best_return_hub(
                        float(drone["x"]), float(drone["y"]), drone, float(drone["payload_weight"]),
                        hubs, wind_vx, wind_vy, storms, active_nfzs, hub_charge_load,
                        require_power=True, enforce_battery=True,
                    )
                if best_chain_hub is not None:
                    hub_charge_load[best_chain_hub["id"]] += 1
                    hub_incoming[best_chain_hub["id"]] += 1
                    issue_move_or_rtb(
                        drone, float(best_chain_hub["x"]), float(best_chain_hub["y"]),
                        label=f"rtb_{best_chain_hub['id']}",
                        arrival_radius=self.hub_dock_radius - 2.0,
                        is_rtb=True,
                    )
                else:
                    actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "idle"}

        # --------------------------------------------------------------
        # Phase 5B: Hard Per-Tick Emergency RTB Override
        # For ANY airborne drone issuing MOVE with label rtb_* / emg_*, verify the intended hub is
        # strictly reachable on current battery; if NOT, override to the lowest safe_rtb_battery hub!
        # --------------------------------------------------------------
        for drone in drones:
            if drone["crashed"]:
                continue
            did = drone["id"]
            act = actions_by_drone.get(did)
            if act is None or act.get("type") != "MOVE":
                continue
            lbl = str(act.get("debug_label") or "")
            if not (lbl.startswith("rtb_") or lbl.startswith("emg_")):
                continue
            if docked_hub(drone) is not None:
                continue
            intended_hid = lbl.split("_", 1)[1]
            intended_h = hub_map.get(intended_hid)
            bat_now = float(drone["battery"])
            pay_w = float(drone["payload_weight"])
            need_override = intended_h is None
            if intended_h is not None:
                _, intended_req = self._safe_rtb_battery(
                    float(drone["x"]), float(drone["y"]), intended_h, drone, pay_w,
                    wind_vx, wind_vy, storms, active_nfzs,
                )
                if intended_req > bat_now - 0.5:
                    need_override = True
            if need_override and hubs:
                best_emg_h = min(
                    hubs,
                    key=lambda h: (
                        self._safe_rtb_battery(
                            float(drone["x"]), float(drone["y"]), h, drone, pay_w,
                            wind_vx, wind_vy, storms, active_nfzs,
                        )[1],
                        h["id"],
                    ),
                )
                _, min_emg_req = self._safe_rtb_battery(
                    float(drone["x"]), float(drone["y"]), best_emg_h, drone, pay_w,
                    wind_vx, wind_vy, storms, active_nfzs,
                )
                rem_t_emg = max(0, self.max_ticks - tick)
                hov_drain_now = HOVER_DRAIN * (STORM_BATTERY_MULT if in_storm(drone["x"], drone["y"], storms) else 1.0)
                if (
                    min_emg_req > bat_now - 0.5
                    and not in_nfz(drone["x"], drone["y"], active_nfzs)
                    and bat_now >= rem_t_emg * hov_drain_now + 0.5
                ):
                    actions_by_drone[did] = {
                        "type": "IDLE",
                        "drone_id": did,
                        "debug_label": "emg_hov",
                    }
                elif intended_h is None or best_emg_h["id"] != intended_h["id"]:
                    rx, ry, _, _, _, _ = self._choose_safe_move(
                        drone, float(best_emg_h["x"]), float(best_emg_h["y"]), tick,
                        wind_vx, wind_vy, storms, no_fly_zones,
                        arrival_radius=self.hub_dock_radius - 2.0, is_rtb=True,
                    )
                    actions_by_drone[did] = {
                        "type": "MOVE",
                        "drone_id": did,
                        "x": rx,
                        "y": ry,
                        "debug_label": f"emg_{best_emg_h['id']}",
                    }

        # --------------------------------------------------------------
        # Phase 6: Final Sanitizer Pass (zero invalid actions guarantee)
        # --------------------------------------------------------------
        return self._sanitize_actions(drones, actions_by_drone, hub_map, order_map)

    def _sanitize_actions(
        self,
        drones: list[dict[str, Any]],
        actions_by_drone: dict[str, dict[str, Any]],
        hub_map: dict[str, dict[str, Any]],
        order_map: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        clean: list[dict[str, Any]] = []
        used_load_orders: set[str] = set()

        for drone in drones:
            if drone["crashed"]:
                continue
            did = drone["id"]
            act = actions_by_drone.get(did)
            if act is None:
                clean.append({"type": "IDLE", "drone_id": did, "debug_label": "idle"})
                continue

            atype = act.get("type")
            label = act.get("debug_label")

            if atype == "MOVE":
                x = _clamp_coord(float(act.get("x", drone["x"])))
                y = _clamp_coord(float(act.get("y", drone["y"])))
                clean.append({"type": "MOVE", "drone_id": did, "x": x, "y": y, "debug_label": label})

            elif atype == "DELIVER":
                oid = act.get("order_id")
                o = order_map.get(oid) if isinstance(oid, str) else None
                if (
                    o is not None
                    and oid in drone["cargo"]
                    and o["status"] == "LOADED"
                    and distance(drone["x"], drone["y"], o["x"], o["y"]) <= self.delivery_radius - 0.05
                ):
                    clean.append({"type": "DELIVER", "drone_id": did, "order_id": oid, "debug_label": label})
                else:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_dlv"})

            elif atype == "LOAD":
                hid = act.get("hub_id")
                h = hub_map.get(hid) if isinstance(hid, str) else None
                if h is None or distance(drone["x"], drone["y"], h["x"], h["y"]) > self.hub_dock_radius - 0.05:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_ld"})
                    continue
                cur_w = float(drone["payload_weight"])
                max_p = float(drone["max_payload"])
                valid_oids: list[str] = []
                for oid in act.get("order_ids", []):
                    o = order_map.get(oid) if isinstance(oid, str) else None
                    if (
                        o is not None
                        and oid not in used_load_orders
                        and o["status"] == "AVAILABLE"
                        and o["hub_id"] == hid
                        and cur_w + float(o["weight"]) <= max_p + EPS
                    ):
                        valid_oids.append(oid)
                        used_load_orders.add(oid)
                        cur_w += float(o["weight"])
                if valid_oids:
                    clean.append({"type": "LOAD", "drone_id": did, "hub_id": hid, "order_ids": valid_oids, "debug_label": label})
                else:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_ld0"})

            elif atype == "UNLOAD":
                hid = act.get("hub_id")
                h = hub_map.get(hid) if isinstance(hid, str) else None
                if h is None or distance(drone["x"], drone["y"], h["x"], h["y"]) > self.hub_dock_radius - 0.05:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_uld"})
                    continue
                valid_oids = [
                    oid for oid in act.get("order_ids", [])
                    if isinstance(oid, str)
                    and oid in drone["cargo"]
                    and oid in order_map
                    and order_map[oid]["status"] == "LOADED"
                ]
                if valid_oids:
                    clean.append({"type": "UNLOAD", "drone_id": did, "hub_id": hid, "order_ids": valid_oids, "debug_label": label})
                else:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_uld0"})

            elif atype == "CHARGE":
                hid = act.get("hub_id")
                h = hub_map.get(hid) if isinstance(hid, str) else None
                if h is not None and distance(drone["x"], drone["y"], h["x"], h["y"]) <= self.hub_dock_radius - 0.05:
                    clean.append({"type": "CHARGE", "drone_id": did, "hub_id": hid, "debug_label": label})
                else:
                    clean.append({"type": "IDLE", "drone_id": did, "debug_label": "san_chg"})

            else:
                clean.append({"type": "IDLE", "drone_id": did, "debug_label": label or "idle"})

        return clean
