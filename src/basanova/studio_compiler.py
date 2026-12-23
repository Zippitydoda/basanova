"""Validation, unified scope_end Basilisk compiler, lighting bands, and exporters."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import yaml

from .constants import REQ_EARTH_KM, compute_orbit_parameters, iter_event_intervals
from .kinematics import circular_position_N
from .models import ActivityTemplate, ComponentSpec, OrbitSpec, ScenarioConfig, ScheduledEvent, SpacecraftConfig
from .studio_models import (
    CommandParameterSpec,
    CommandPointingEffect,
    CommandPowerEffect,
    CommandSpec,
    MacroSpec,
    MacroStepSpec,
    StudioComponentSpec,
    StudioWorkspace,
)

_EPS = 1e-6


@dataclass(frozen=True)
class ValidationIssue:  # pylint: disable=too-many-instance-attributes
    """Structured error or warning reported against a StudioWorkspace."""

    severity: str
    code: str
    message: str
    macro_id: str | None = None
    step_id: str | None = None
    placement_id: str | None = None
    component_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dictionary."""
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "macroId": self.macro_id,
            "stepId": self.step_id,
            "placementId": self.placement_id,
            "componentId": self.component_id,
        }


class StudioValidationError(ValueError):
    """Raised when attempting to compile a StudioWorkspace containing hard errors."""

    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = list(issues)
        errors = [item.message for item in self.issues if item.severity == "error"]
        summary = "; ".join(errors[:3])
        if len(errors) > 3:
            summary += f" (+{len(errors) - 3} more)"
        super().__init__(f"Studio validation failed: {summary}")


@dataclass(frozen=True)
class _AttitudeState:
    pointing: str = "sun"
    boresight: str = "panel"
    off_sun_deg: float = 0.0
    target_lon_deg: float | None = None
    target_lat_deg: float = 0.0


@dataclass(frozen=True)
class _Invocation:  # pylint: disable=too-many-instance-attributes
    t_cmd: float
    scope_end: float
    order: int
    placement_id: str
    macro_id: str
    macro_name: str
    component: StudioComponentSpec
    command: CommandSpec
    args: dict[str, Any]


@dataclass(frozen=True)
class _ChannelEvent:
    t_start: float
    scope_end: float
    duration: float | None
    order: int
    macro_name: str
    value: Any


@dataclass(frozen=True)
class _StateSpan:
    start: float
    end: float
    macro_name: str
    value: Any


@dataclass(frozen=True)
class _OrbitGeom:
    period_sec: float
    total_sec: float
    r_orb_m: float
    inc_rad: float
    raan_rad: float
    f0_rad: float
    max_orbits: int


@dataclass(frozen=True)
class _ElemSlice:
    start: float
    end: float
    comp_watts: dict[str, tuple[float, bool]]
    attitude: _AttitudeState
    label: str


def _orbit_geom(orbit: OrbitSpec) -> _OrbitGeom:
    _, _, r_orb_m, period_sec, f0_rad = compute_orbit_parameters(altitude_km=orbit.altitude_km)
    return _OrbitGeom(
        period_sec=period_sec,
        total_sec=orbit.num_orbits * period_sec,
        r_orb_m=r_orb_m,
        inc_rad=math.radians(orbit.inclination_deg),
        raan_rad=math.radians(orbit.raan_deg),
        f0_rad=f0_rad,
        max_orbits=max(1, math.ceil(orbit.num_orbits - 1e-9)),
    )


def _err(code: str, msg: str, ctx: tuple[str | None, str | None, str | None] = (None, None, None)) -> ValidationIssue:
    return ValidationIssue("error", code, msg, macro_id=ctx[0], step_id=ctx[1], component_id=ctx[2])


def _detect_macro_cycles(macro_map: dict[str, MacroSpec]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    state: dict[str, int] = {}
    reported: set[tuple[str, str]] = set()

    def dfs(macro_id: str, stack: list[str]) -> None:
        state[macro_id] = 1
        for step in macro_map[macro_id].steps:
            target = step.sub_macro_id if step.kind == "macro" else None
            if not target or target not in macro_map:
                continue
            if state.get(target, 0) == 1 and (macro_id, target) not in reported:
                reported.add((macro_id, target))
                cycle = " -> ".join([*stack[stack.index(target) :], target])
                msg = f"Circular macro reference detected: {cycle}"
                issues.append(_err("CIRCULAR_MACRO", msg, (macro_id, step.step_id, None)))
            elif state.get(target, 0) == 0:
                dfs(target, [*stack, target])
        state[macro_id] = 2

    for mid in macro_map:
        if state.get(mid, 0) == 0:
            dfs(mid, [mid])
    return issues


def _validate_numeric_arg(param: CommandParameterSpec, val: Any, ctx: tuple[str, str, str]) -> ValidationIssue | None:
    if isinstance(val, bool):
        return _err("INVALID_ARG_TYPE", f"Parameter '{param.name}' must be numeric, not boolean.", ctx)
    try:
        num = float(val)
    except (TypeError, ValueError):
        return _err("INVALID_ARG_TYPE", f"Parameter '{param.name}' must be numeric, got {val!r}.", ctx)
    err_msg: str | None = None
    err_code = "ARG_OUT_OF_RANGE"
    if not math.isfinite(num):
        err_code, err_msg = "NON_FINITE_ARG", f"Parameter '{param.name}' must be finite."
    elif param.param_type == "integer" and not num.is_integer():
        err_code, err_msg = "INVALID_ARG_TYPE", f"Parameter '{param.name}' must be an integer, got {val!r}."
    elif param.min_val is not None and num < param.min_val - 1e-9:
        err_msg = f"Parameter '{param.name}' ({num:g}) is below min {param.min_val:g}."
    elif param.max_val is not None and num > param.max_val + 1e-9:
        err_msg = f"Parameter '{param.name}' ({num:g}) exceeds max {param.max_val:g}."
    return _err(err_code, err_msg, ctx) if err_msg is not None else None


def _validate_arg(param: CommandParameterSpec, val: Any, ctx: tuple[str, str, str]) -> ValidationIssue | None:
    if val is None:
        return _err("MISSING_ARG", f"Parameter '{param.name}' is required.", ctx)
    if param.param_type == "boolean":
        return (
            None
            if isinstance(val, bool)
            else _err("INVALID_ARG_TYPE", f"Parameter '{param.name}' must be boolean.", ctx)
        )
    if param.param_type in {"float", "integer"}:
        return _validate_numeric_arg(param, val, ctx)
    if param.param_type == "enum" and param.enum_values and str(val) not in param.enum_values:
        msg = f"Parameter '{param.name}' value '{val}' not in {list(param.enum_values)}."
        return _err("INVALID_ENUM", msg, ctx)
    return None


def _validate_step(
    macro: MacroSpec,
    step: MacroStepSpec,
    comp_map: dict[str, StudioComponentSpec],
    macro_map: dict[str, MacroSpec],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if not math.isfinite(step.delay_sec) or step.delay_sec < 0.0:
        msg = f"Macro '{macro.name}' delay must be finite and >= 0 s."
        issues.append(_err("INVALID_DELAY", msg, (macro.id, step.step_id, None)))
    if step.kind == "macro":
        if not step.sub_macro_id or step.sub_macro_id not in macro_map:
            msg = f"Macro '{macro.name}' references missing sub-macro '{step.sub_macro_id}'."
            issues.append(_err("MISSING_SUB_MACRO", msg, (macro.id, step.step_id, None)))
        return issues
    comp = comp_map.get(step.component_id or "")
    if comp is None:
        msg = f"Macro '{macro.name}' references deleted component '{step.component_id}'."
        return [*issues, _err("MISSING_COMPONENT", msg, (macro.id, step.step_id, step.component_id))]
    cmd = comp.command_by_id(step.command_id or "")
    if cmd is None:
        msg = f"Macro '{macro.name}' references missing command '{step.command_id}' on '{comp.name}'."
        return [*issues, _err("MISSING_COMMAND", msg, (macro.id, step.step_id, comp.id))]
    for param in cmd.parameters:
        issue = _validate_arg(param, step.args.get(param.name, param.default), (macro.id, step.step_id, comp.id))
        if issue is not None:
            issues.append(issue)
    return issues


def _validate_placements(
    workspace: StudioWorkspace,
    macro_map: dict[str, MacroSpec],
    geom: _OrbitGeom | None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    active_geom = geom if geom is not None else _OrbitGeom(5676.0, 5676.0, 6878137.0, 0.0, 0.0, 0.0, 1)
    for plc in workspace.placements:
        if not plc.enabled:
            continue
        label = plc.label or plc.placement_id
        if plc.macro_id not in macro_map:
            msg = f"Placement '{label}' references missing macro."
            issues.append(ValidationIssue("error", "MISSING_MACRO", msg, plc.macro_id, placement_id=plc.placement_id))
            continue
        if not math.isfinite(plc.start_sec) or plc.start_sec < 0.0:
            msg = f"Placement '{label}' start must be >= 0 s."
            issues.append(
                ValidationIssue("error", "INVALID_START_TIME", msg, plc.macro_id, placement_id=plc.placement_id)
            )
            continue
        try:
            probe = ScheduledEvent("check", plc.start_sec, 1.0, plc.orbit)
            iter_event_intervals(probe, active_geom.period_sec, active_geom.total_sec + 1.0, active_geom.max_orbits)
        except ValueError as exc:
            msg = f"Placement '{label}': {exc}"
            issues.append(
                ValidationIssue("error", "INVALID_ORBIT_SELECTOR", msg, plc.macro_id, placement_id=plc.placement_id)
            )
    return issues


def _resolve_duration(dur_sec: float | None, dur_param: str | None, args: dict[str, Any]) -> float | None:
    if dur_param and args.get(dur_param) is not None:
        val = float(args[dur_param])
        return val if val > 0.0 else None
    return float(dur_sec) if dur_sec is not None and dur_sec > 0.0 else None


def _resolve_power_watts(effect: CommandPowerEffect, args: dict[str, Any]) -> float:
    watts = effect.base_watts
    if effect.mode_param and str(args.get(effect.mode_param, "")) in effect.mode_watts_map:
        watts = effect.mode_watts_map[str(args[effect.mode_param])]
    if effect.scale_param and args.get(effect.scale_param) is not None:
        watts += effect.watts_per_unit * abs(float(args[effect.scale_param]))
    return max(0.0, float(watts))


def _resolve_attitude(effect: CommandPointingEffect, args: dict[str, Any]) -> _AttitudeState:
    boresight = (
        str(args[effect.boresight_param])
        if effect.boresight_param and args.get(effect.boresight_param)
        else effect.boresight
    )
    off_sun = (
        float(args[effect.off_sun_param])
        if effect.off_sun_param and args.get(effect.off_sun_param) is not None
        else effect.off_sun_deg
    )
    use_custom = bool(args.get(effect.use_custom_coords_param, False)) if effect.use_custom_coords_param else True
    lon_deg = effect.target_lon_deg
    lat_deg = effect.target_lat_deg
    if effect.pointing == "ground_target":
        if not use_custom:
            lon_deg = None
        elif effect.target_lon_param and args.get(effect.target_lon_param) is not None:
            lon_deg = float(args[effect.target_lon_param])
        if use_custom and effect.target_lat_param and args.get(effect.target_lat_param) is not None:
            lat_deg = float(args[effect.target_lat_param])
    return _AttitudeState(effect.pointing, boresight, off_sun, lon_deg, lat_deg)


def _resolved_args(cmd: CommandSpec, raw_args: dict[str, Any]) -> dict[str, Any]:
    return {**{p.name: p.default for p in cmd.parameters}, **{k: v for k, v in raw_args.items() if v is not None}}


def _flatten_macro(
    macro: MacroSpec,
    timing: tuple[float, float],
    ctx: tuple[str, dict[str, StudioComponentSpec], dict[str, MacroSpec], list[int]],
    out: list[_Invocation],
    visited: frozenset[str] = frozenset(),
) -> float:
    if macro.id in visited:
        return timing[0]
    placement_id, comp_map, macro_map, counter = ctx
    cursor, scope_end = timing
    next_visited = visited | {macro.id}
    for step in macro.steps:
        cursor += max(0.0, float(step.delay_sec))
        if step.kind == "macro" and step.sub_macro_id in macro_map:
            cursor = _flatten_macro(macro_map[step.sub_macro_id], (cursor, scope_end), ctx, out, next_visited)
            continue
        comp = comp_map.get(step.component_id or "")
        cmd = comp.command_by_id(step.command_id or "") if comp is not None else None
        if comp is None or cmd is None:
            continue
        out.append(
            _Invocation(
                cursor, scope_end, counter[0], placement_id, macro.id, macro.name,
                comp, cmd, _resolved_args(cmd, step.args),
            )
        )
        counter[0] += 1
    return cursor


def _expand_invocations(workspace: StudioWorkspace, geom: _OrbitGeom) -> list[_Invocation]:
    """Expand all enabled placements into chronological invocations with individual ``scope_end``."""
    comp_map = workspace.component_map()
    macro_map = workspace.macro_map()
    counter = [0]
    out: list[_Invocation] = []
    for plc in workspace.placements:
        if not plc.enabled or plc.macro_id not in macro_map:
            continue
        macro = macro_map[plc.macro_id]
        ctx = (plc.placement_id, comp_map, macro_map, counter)
        if plc.orbit == "absolute":
            _flatten_macro(macro, (plc.start_sec, geom.total_sec), ctx, out)
            continue
        probe = ScheduledEvent(macro.name, plc.start_sec, 1.0, plc.orbit)
        for t_fire, _ in iter_event_intervals(probe, geom.period_sec, geom.total_sec + 1.0, geom.max_orbits):
            orb_idx = min(geom.max_orbits - 1, max(0, int(t_fire // geom.period_sec)))
            scope_end = min((orb_idx + 1) * geom.period_sec, geom.total_sec)
            _flatten_macro(macro, (t_fire, scope_end), ctx, out)
    out.sort(key=lambda inv: (inv.t_cmd, inv.order))
    return out


def _collect_conflicts(invocations: list[_Invocation]) -> list[ValidationIssue]:
    warnings: list[ValidationIssue] = []
    seen: dict[tuple[str, float], _Invocation] = {}
    for inv in invocations:
        t_bucket = round(inv.t_cmd, 3)
        targets = (
            ([f"comp:{inv.component.id}"] if inv.command.power_effect else [])
            + (["adcs"] if inv.command.pointing_effect else [])
        )
        for target in targets:
            prev = seen.get((target, t_bucket))
            if prev is not None and prev.placement_id != inv.placement_id:
                label = "ADCS pointing" if target == "adcs" else inv.component.name
                msg = (
                    f"Simultaneous command conflict on {label} at t={inv.t_cmd / 60.0:.2f} min "
                    f"('{prev.macro_name}' vs '{inv.macro_name}')."
                )
                warnings.append(
                    ValidationIssue(
                        "warning", "SIMULTANEOUS_TARGET_CONFLICT", msg,
                        inv.macro_id, placement_id=inv.placement_id, component_id=inv.component.id,
                    )
                )
            seen[(target, t_bucket)] = inv
    return warnings


def _can_fold_periodic_all(workspace: StudioWorkspace, orbit: OrbitSpec) -> bool:
    enabled = [plc for plc in workspace.placements if plc.enabled]
    return (
        bool(enabled)
        and all(plc.orbit == "all" for plc in enabled)
        and orbit.num_orbits >= 1.0
        and abs(orbit.num_orbits - round(orbit.num_orbits)) <= 1e-9
    )


def _validate_and_expand(
    workspace: StudioWorkspace,
    orbit: OrbitSpec | None,
) -> tuple[list[ValidationIssue], _OrbitGeom | None, list[_Invocation], str]:
    comp_map = workspace.component_map()
    macro_map = workspace.macro_map()
    geom = _orbit_geom(orbit) if orbit is not None else None
    issues = _detect_macro_cycles(macro_map)
    for macro in workspace.macros:
        for step in macro.steps:
            issues.extend(_validate_step(macro, step, comp_map, macro_map))
    issues.extend(_validate_placements(workspace, macro_map, geom))
    if orbit is None or geom is None or any(item.severity == "error" for item in issues):
        return issues, geom, [], "absolute"
    if _can_fold_periodic_all(workspace, orbit):
        geom1 = _orbit_geom(dataclasses.replace(orbit, num_orbits=1.0))
        inv1 = _expand_invocations(workspace, geom1)
        if all(inv.t_cmd < geom1.period_sec - _EPS for inv in inv1):
            issues.extend(_collect_conflicts(inv1))
            return issues, geom1, inv1, "all"
    inv_full = _expand_invocations(workspace, geom)
    issues.extend(_collect_conflicts(inv_full))
    return issues, geom, inv_full, "absolute"


def validate_studio_workspace(workspace: StudioWorkspace, orbit: OrbitSpec | None = None) -> list[ValidationIssue]:
    """Validate references, cycles, parameter bounds, and timeline conflicts."""
    return _validate_and_expand(workspace, orbit)[0]


def _build_channel_spans(events: list[_ChannelEvent]) -> list[_StateSpan]:
    ordered = sorted(events, key=lambda item: (item.t_start, item.order))
    spans: list[_StateSpan] = []
    for idx, ev in enumerate(ordered):
        if ev.t_start >= ev.scope_end - _EPS:
            continue
        t_end = ev.scope_end if ev.duration is None else min(ev.scope_end, ev.t_start + ev.duration)
        if idx + 1 < len(ordered):
            next_start = ordered[idx + 1].t_start
            if next_start <= ev.t_start + _EPS:
                continue
            t_end = min(t_end, next_start)
        if t_end > ev.t_start + _EPS:
            spans.append(_StateSpan(ev.t_start, t_end, ev.macro_name, ev.value))
    return spans


def _freeze_midpoint_target(att: _AttitudeState, span: tuple[float, float], geom: _OrbitGeom) -> _AttitudeState:
    if att.pointing != "ground_target" or att.target_lon_deg is not None:
        return att
    t_mid = 0.5 * (span[0] + span[1])
    mean_anom = geom.f0_rad + (2.0 * math.pi / geom.period_sec) * t_mid
    pos = circular_position_N(geom.r_orb_m, geom.inc_rad, mean_anom, raan_rad=geom.raan_rad)
    norm = max(1e-6, float(np.linalg.norm(pos)))
    return dataclasses.replace(
        att,
        target_lon_deg=math.degrees(math.atan2(float(pos[1]), float(pos[0]))),
        target_lat_deg=math.degrees(math.asin(max(-1.0, min(1.0, float(pos[2]) / norm)))),
    )


def _advance_span_cursor(spans: list[_StateSpan], cursor: int, t_mid: float) -> tuple[int, _StateSpan | None]:
    n_spans = len(spans)
    while cursor < n_spans and spans[cursor].end <= t_mid:
        cursor += 1
    if cursor < n_spans and spans[cursor].start <= t_mid < spans[cursor].end:
        return cursor, spans[cursor]
    return cursor, None


@dataclass
class _ChannelSweep:
    comp_spans: dict[str, list[_StateSpan]]
    att_spans: list[_StateSpan]
    comp_cursors: dict[str, int]
    att_cursor: int = 0

    def sample_at(self, t_mid: float) -> tuple[dict[str, tuple[float, bool]], _AttitudeState, list[str]]:
        """Advance channel cursors to ``t_mid`` and return active watts, attitude, and macro names."""
        cur_watts: dict[str, tuple[float, bool]] = {}
        names: list[str] = []
        for cid, sp_list in self.comp_spans.items():
            cursor, active_sp = _advance_span_cursor(sp_list, self.comp_cursors[cid], t_mid)
            self.comp_cursors[cid] = cursor
            if active_sp is not None:
                cur_watts[cid] = (float(active_sp.value), True)
                if active_sp.macro_name not in names:
                    names.append(active_sp.macro_name)
        self.att_cursor, att_sp = _advance_span_cursor(self.att_spans, self.att_cursor, t_mid)
        cur_att: _AttitudeState = att_sp.value if att_sp is not None else _AttitudeState()
        if att_sp is not None and att_sp.macro_name not in names:
            names.append(att_sp.macro_name)
        return cur_watts, cur_att, names


def _extract_channels(
    invocations: list[_Invocation],
    geom: _OrbitGeom,
) -> tuple[dict[str, list[_StateSpan]], list[_StateSpan]]:
    comp_events: dict[str, list[_ChannelEvent]] = {}
    att_events: list[_ChannelEvent] = []
    for inv in invocations:
        if inv.command.power_effect is not None:
            pw = inv.command.power_effect
            dur = _resolve_duration(pw.duration_sec, pw.duration_param, inv.args)
            comp_events.setdefault(inv.component.id, []).append(
                _ChannelEvent(
                    inv.t_cmd, inv.scope_end, dur, inv.order, inv.macro_name, _resolve_power_watts(pw, inv.args)
                )
            )
        if inv.command.pointing_effect is not None:
            pt = inv.command.pointing_effect
            dur = _resolve_duration(pt.duration_sec, pt.duration_param, inv.args)
            att_events.append(
                _ChannelEvent(
                    inv.t_cmd, inv.scope_end, dur, inv.order, inv.macro_name, _resolve_attitude(pt, inv.args)
                )
            )
    comp_spans = {cid: _build_channel_spans(ev_list) for cid, ev_list in comp_events.items()}
    att_spans = [
        dataclasses.replace(sp, value=_freeze_midpoint_target(sp.value, (sp.start, sp.end), geom))
        for sp in _build_channel_spans(att_events)
    ]
    return comp_spans, att_spans


def _build_slice(
    interval: tuple[float, float],
    sweep: _ChannelSweep,
    nominal_watts: dict[str, tuple[float, bool]],
) -> _ElemSlice | None:
    t0, t1 = interval
    cur_watts, cur_att, names = sweep.sample_at(0.5 * (t0 + t1))
    if (
        cur_att == _AttitudeState()
        and not names
        and all(
            abs(w - nominal_watts[cid][0]) < 1e-9 and exp == nominal_watts[cid][1]
            for cid, (w, exp) in cur_watts.items()
        )
    ):
        return None
    return _ElemSlice(t0, t1, cur_watts, cur_att, " + ".join(names) if names else "charging")


def _slice_to_elementary(
    invocations: list[_Invocation], workspace: StudioWorkspace, geom: _OrbitGeom
) -> list[_ElemSlice]:
    if not invocations:
        return []
    comp_spans, att_spans = _extract_channels(invocations, geom)
    sweep = _ChannelSweep(comp_spans, att_spans, {cid: 0 for cid in comp_spans})
    all_spans = [sp for lst in [*comp_spans.values(), att_spans] for sp in lst]
    points = sorted({0.0, geom.total_sec, *(t for sp in all_spans for t in (sp.start, sp.end))})
    nominal_watts = {c.id: (c.idle_watts, c.explicit_default) for c in workspace.components}
    slices = [
        sl
        for t0, t1 in zip(points, points[1:])
        if t1 - t0 > _EPS and (sl := _build_slice((t0, t1), sweep, nominal_watts)) is not None
    ]
    return slices


def _coalesce_slices(slices: list[_ElemSlice]) -> list[_ElemSlice]:
    merged: list[_ElemSlice] = []
    for cur in sorted(slices, key=lambda s: (s.start, s.end)):
        if (
            merged
            and abs(merged[-1].end - cur.start) <= _EPS
            and merged[-1].comp_watts == cur.comp_watts
            and merged[-1].attitude == cur.attitude
            and merged[-1].label == cur.label
        ):
            merged[-1] = dataclasses.replace(merged[-1], end=cur.end)
        else:
            merged.append(cur)
    return merged


def _ensure_mode_key(modes: dict[str, float], target_w: float) -> str:
    rounded = round(float(target_w), 6)
    for key, val in modes.items():
        if abs(val - rounded) < 1e-6:
            return key
    new_key = f"w_{rounded:.4f}".rstrip("0").rstrip(".").replace("-", "m").replace(".", "_")
    modes[new_key] = max(0.0, rounded)
    return new_key


def _compile_single_component(
    comp: StudioComponentSpec,
    base_comp: ComponentSpec | None,
    extra_watts: set[float],
) -> tuple[ComponentSpec, dict[tuple[str, float], str], str]:
    modes = dict(base_comp.modes) if base_comp is not None else {}
    def_key = _ensure_mode_key(modes, comp.idle_watts)
    ecl_key = _ensure_mode_key(modes, comp.eclipse_watts) if comp.eclipse_watts is not None else None
    mapping = {(comp.id, round(float(comp.idle_watts), 6)): def_key}
    for target_w in sorted(extra_watts):
        mapping[(comp.id, target_w)] = _ensure_mode_key(modes, target_w)
    return ComponentSpec(comp.id, modes, def_key, ecl_key, comp.description), mapping, def_key


def _build_compiled_components(
    workspace: StudioWorkspace,
    base_spacecraft: SpacecraftConfig,
    slices: list[_ElemSlice],
) -> tuple[dict[str, ComponentSpec], dict[str, str], dict[tuple[str, float], str]]:
    if not workspace.components:
        return {"_bus_idle": ComponentSpec("_bus_idle", {"off": 0.0}, "off")}, {}, {}
    extra_watts: dict[str, set[float]] = {c.id: set() for c in workspace.components}
    for sl in slices:
        for cid, (watts, _) in sl.comp_watts.items():
            if cid in extra_watts:
                extra_watts[cid].add(round(float(watts), 6))
    compiled: dict[str, ComponentSpec] = {}
    default_modes: dict[str, str] = {}
    watt_to_mode: dict[tuple[str, float], str] = {}
    for comp in workspace.components:
        spec, mapping, def_key = _compile_single_component(
            comp, base_spacecraft.components.get(comp.id), extra_watts[comp.id]
        )
        compiled[comp.id] = spec
        watt_to_mode.update(mapping)
        if comp.explicit_default:
            default_modes[comp.id] = def_key
    return compiled, default_modes, watt_to_mode


def _slices_to_events(
    merged: list[_ElemSlice],
    safe_base: dict[str, ActivityTemplate],
    compiled_comps: dict[str, ComponentSpec],
    watt_to_mode: dict[tuple[str, float], str],
    event_orbit: str = "absolute",
) -> tuple[dict[str, ActivityTemplate], list[ScheduledEvent]]:
    scen_acts: dict[str, ActivityTemplate] = {}
    events: list[ScheduledEvent] = []
    for sl in merged:
        if sl.label not in safe_base and sl.label not in scen_acts:
            scen_acts[sl.label] = ActivityTemplate(
                sl.label, sl.attitude.pointing, sl.attitude.boresight, off_sun_deg=sl.attitude.off_sun_deg
            )
        ev_modes = {
            cid: watt_to_mode[(cid, round(float(w), 6))]
            for cid, (w, _) in sl.comp_watts.items()
            if cid in compiled_comps
        }
        events.append(
            ScheduledEvent(
                sl.label, sl.start, sl.end - sl.start, event_orbit,
                sl.attitude.pointing, sl.attitude.boresight, sl.attitude.off_sun_deg,
                sl.attitude.target_lon_deg, sl.attitude.target_lat_deg, ev_modes, sl.label,
            )
        )
    return scen_acts, events


def compile_studio_workspace(
    workspace: StudioWorkspace,
    base_spacecraft: SpacecraftConfig,
    base_scenario: ScenarioConfig,
    *,
    orbit: OrbitSpec | None = None,
    initial_soc_pct: float | None = None,
) -> tuple[SpacecraftConfig, ScenarioConfig, list[ValidationIssue]]:
    """Compile a StudioWorkspace into validated Basilisk SpacecraftConfig & ScenarioConfig."""
    active_orbit = orbit if orbit is not None else base_scenario.orbit
    issues, sweep_geom, invocations, event_orbit = _validate_and_expand(workspace, active_orbit)
    if any(item.severity == "error" for item in issues):
        raise StudioValidationError(issues)

    init_soc = float(initial_soc_pct) if initial_soc_pct is not None else base_scenario.initial_soc_pct
    assert sweep_geom is not None
    sc_out, scen_out = _assemble_compiled_configs(
        workspace,
        base_spacecraft,
        base_scenario,
        (active_orbit, init_soc),
        (sweep_geom, invocations, event_orbit),
    )
    return sc_out, scen_out, issues


def _assemble_compiled_configs(
    workspace: StudioWorkspace,
    base_spacecraft: SpacecraftConfig,
    base_scenario: ScenarioConfig,
    overrides: tuple[OrbitSpec, float | None],
    expanded: tuple[_OrbitGeom, list[_Invocation], str],
) -> tuple[SpacecraftConfig, ScenarioConfig]:
    merged = _coalesce_slices(_slice_to_elementary(expanded[1], workspace, expanded[0]))
    compiled_comps, default_modes, watt_to_mode = _build_compiled_components(workspace, base_spacecraft, merged)
    safe_base = _filter_base_activities(base_spacecraft.activities, compiled_comps)
    scen_acts, events = _slices_to_events(merged, safe_base, compiled_comps, watt_to_mode, event_orbit=expanded[2])
    sc_out = dataclasses.replace(base_spacecraft, components=compiled_comps, activities=safe_base)
    sc_out.validate()
    scen_out = dataclasses.replace(
        base_scenario, orbit=overrides[0], initial_soc_pct=overrides[1],
        default_component_modes=default_modes, activities=scen_acts, events=events,
    )
    scen_out.validate_against(sc_out)
    return sc_out, scen_out


def _filter_base_activities(
    activities: dict[str, ActivityTemplate],
    compiled_comps: dict[str, ComponentSpec],
) -> dict[str, ActivityTemplate]:
    return {
        name: dataclasses.replace(
            act,
            component_modes={
                k: v for k, v in act.component_modes.items() if k in compiled_comps and v in compiled_comps[k].modes
            },
        )
        for name, act in activities.items()
    }


def _fmt_rel_time(sec: float) -> str:
    hh, rem = divmod(max(0, int(round(sec))), 3600)
    mm, ss = divmod(rem, 60)
    return f"R+{hh:02d}:{mm:02d}:{ss:02d}"


def _parse_epoch_utc(epoch_utc: str) -> datetime:
    try:
        dt = datetime.fromisoformat(epoch_utc.strip().replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def export_studio_json(workspace: StudioWorkspace) -> str:
    """Export complete StudioWorkspace as formatted JSON."""
    return json.dumps(workspace.to_dict(), indent=2)


def _format_seq_macro(
    macro: MacroSpec, comp_map: dict[str, StudioComponentSpec], macro_map: dict[str, MacroSpec]
) -> list[str]:
    lines = [f"MACRO {macro.name} (id={macro.id})"]
    if macro.trigger_notes:
        lines.append(f"  # Trigger: {macro.trigger_notes}")
    elapsed = 0.0
    for step in macro.steps:
        elapsed += max(0.0, step.delay_sec)
        if step.kind == "macro":
            sub_name = macro_map[step.sub_macro_id].name if step.sub_macro_id in macro_map else str(step.sub_macro_id)
            lines.append(f"  {_fmt_rel_time(elapsed)} [MACRO] CALL {sub_name}()")
            continue
        comp = comp_map.get(step.component_id or "")
        if comp is None:
            lines.append(f"  {_fmt_rel_time(elapsed)} [ERROR] MISSING_COMPONENT {step.component_id}")
            continue
        cmd = comp.command_by_id(step.command_id or "")
        cmd_name = cmd.name if cmd is not None else str(step.command_id)
        arg_str = ", ".join(f"{k}={v!r}" for k, v in step.args.items())
        line = f"  {_fmt_rel_time(elapsed)} [APID {comp.apid:03d}] {comp.subsystem}.{comp.name}.{cmd_name}({arg_str})"
        lines.append(line)
    return [*lines, "END MACRO", ""]


def export_flight_seq(workspace: StudioWorkspace, period_sec: float, num_orbits: float) -> str:
    """Export flight-style ``.seq`` RTS macro definitions and ATS UTC timeline entries."""
    comp_map = workspace.component_map()
    macro_map = workspace.macro_map()
    lines = [
        "# B.A.S.A. Nova Flight Sequence Export (.seq)",
        f"# Epoch UTC: {workspace.epoch_utc}",
        f"# Orbital Period: {period_sec / 60.0:.2f} min | Orbits: {num_orbits:g}",
        "",
        "## RTS MACROS",
    ]
    for macro in workspace.macros:
        lines.extend(_format_seq_macro(macro, comp_map, macro_map))
    lines.append("## ATS TIMELINE")
    epoch = _parse_epoch_utc(workspace.epoch_utc)
    max_orbits = max(1, math.ceil(num_orbits - 1e-9))
    for plc in workspace.placements:
        if not plc.enabled or plc.macro_id not in macro_map:
            continue
        macro_name = macro_map[plc.macro_id].name
        try:
            probe = ScheduledEvent(macro_name, plc.start_sec, 1.0, plc.orbit)
            intervals = iter_event_intervals(probe, period_sec, num_orbits * period_sec + 1.0, max_orbits)
        except ValueError:
            continue
        for t_fire, _ in intervals:
            stamp = (epoch + timedelta(seconds=t_fire)).strftime("%Y-%m-%dT%H:%M:%SZ")
            lines.append(f"{stamp}  EXEC_RTS {macro_name}  # {plc.label or macro_name}")
    return "\n".join(lines) + "\n"


def _event_to_yaml_dict(ev: ScheduledEvent) -> dict[str, Any]:
    out: dict[str, Any] = {
        "orbit": list(ev.orbit) if isinstance(ev.orbit, list) else ev.orbit,
        "start_sec": round(ev.start_sec, 3),
        "duration_sec": round(ev.duration_sec, 3),
        "activity": ev.activity,
        "label": ev.label,
        "pointing": ev.pointing,
        "boresight": ev.boresight,
        "component_modes": dict(ev.component_modes),
    }
    if ev.off_sun_deg is not None:
        out["off_sun_deg"] = round(ev.off_sun_deg, 4)
    if ev.target_lon_deg is not None:
        out["target_lon_deg"] = round(ev.target_lon_deg, 5)
        out["target_lat_deg"] = round(ev.target_lat_deg, 5)
    return out


def export_basanova_yaml(spacecraft_cfg: SpacecraftConfig, scenario_cfg: ScenarioConfig) -> str:
    """Export compiled spacecraft and scenario configs as reloadable B.A.S.A. Nova YAML."""
    all_acts = {**spacecraft_cfg.activities, **scenario_cfg.activities}
    payload = {
        "spacecraft": {
            "name": spacecraft_cfg.name,
            "mass_kg": spacecraft_cfg.mass_kg,
            "solar_array": {
                "max_power_w": spacecraft_cfg.solar_array.max_power_w,
                "efficiency": spacecraft_cfg.solar_array.efficiency,
                "panel_normal_B": list(spacecraft_cfg.solar_array.panel_normal_B),
            },
            "geometry": {
                "camera_boresight_B": list(spacecraft_cfg.geometry.camera_boresight_B),
                "antenna_boresight_B": list(spacecraft_cfg.geometry.antenna_boresight_B),
            },
            "battery": {
                "capacity_wh": spacecraft_cfg.battery.capacity_wh,
                "min_soc_pct": spacecraft_cfg.battery.min_soc_pct,
                "default_initial_soc_pct": spacecraft_cfg.battery.default_initial_soc_pct,
            },
            "components": {
                cid: {"default_mode": c.default_mode, "eclipse_mode": c.eclipse_mode, "modes": dict(c.modes)}
                for cid, c in spacecraft_cfg.components.items()
            },
        },
        "scenario": {
            "name": scenario_cfg.name,
            "orbit": dataclasses.asdict(scenario_cfg.orbit),
            "initial_soc_pct": scenario_cfg.initial_soc_pct,
            "auto_eclipse_heaters": scenario_cfg.auto_eclipse_heaters,
            "default_activity": scenario_cfg.default_activity,
            "default_component_modes": dict(scenario_cfg.default_component_modes),
            "activities": {
                name: {
                    "pointing": act.pointing,
                    "boresight": act.boresight,
                    "off_sun_deg": act.off_sun_deg,
                    "component_modes": dict(act.component_modes),
                }
                for name, act in all_acts.items()
            },
            "events": [_event_to_yaml_dict(ev) for ev in scenario_cfg.events],
        },
    }
    return yaml.safe_dump(payload, sort_keys=False)


def _eclipse_geometry(orbit: OrbitSpec, earth_m: float, r_orb_m: float) -> tuple[float, float] | None:
    raan_rad = math.radians(orbit.raan_deg)
    sun_p = math.cos(raan_rad)
    sun_q = -math.sin(raan_rad) * math.cos(math.radians(orbit.inclination_deg))
    cos_beta = math.hypot(sun_p, sun_q)
    cos_limit = math.sqrt(max(0.0, 1.0 - min(1.0, earth_m / r_orb_m) ** 2))
    if cos_beta <= cos_limit + 1e-12:
        return None
    return math.atan2(sun_q, sun_p), math.acos(min(1.0, cos_limit / cos_beta))


def _collect_eclipse_bands(
    orbit: OrbitSpec,
    earth_m: float,
    r_orb_m: float,
    period_sec: float,
    f0_rad: float,
) -> list[list[float]]:
    geom = _eclipse_geometry(orbit, earth_m, r_orb_m)
    if geom is None:
        return []
    mean_motion = 2.0 * math.pi / period_sec
    total_sec = orbit.num_orbits * period_sec
    center_0 = (geom[0] + math.pi - f0_rad) % (2.0 * math.pi)
    bands: list[list[float]] = []
    for orb_idx in range(-1, int(math.ceil(orbit.num_orbits)) + 2):
        center = center_0 + 2.0 * math.pi * orb_idx
        t_in = max(0.0, (center - geom[1]) / mean_motion)
        t_out = min(total_sec, (center + geom[1]) / mean_motion)
        if t_out - t_in > 1e-3:
            bands.append([round(t_in, 1), round(t_out, 1)])
    return bands


def compute_orbit_lighting_bands(orbit: OrbitSpec, samples_per_orbit: int = 120) -> dict[str, Any]:
    """Compute analytical cylindrical-shadow sunlit/eclipse intervals for the ATS timeline UI."""
    del samples_per_orbit
    _, earth_m, r_orb_m, period_sec, f0_rad = compute_orbit_parameters(
        altitude_km=orbit.altitude_km,
        start_at=orbit.start_at,
        initial_true_anomaly_deg=orbit.initial_true_anomaly_deg,
        inclination_deg=orbit.inclination_deg,
        raan_deg=orbit.raan_deg,
    )
    total_sec = orbit.num_orbits * period_sec
    return {
        "reqKm": round(REQ_EARTH_KM, 3),
        "altitudeKm": float(orbit.altitude_km),
        "periodSec": round(float(period_sec), 3),
        "numOrbits": float(orbit.num_orbits),
        "totalSec": round(float(total_sec), 3),
        "eclipseBands": _collect_eclipse_bands(orbit, earth_m, r_orb_m, period_sec, f0_rad),
    }
