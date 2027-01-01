"""Pure-Python helpers for spacecraft component power tables, CRUD, and reference reconciliation."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..models import (
    ActivityTemplate,
    ComponentSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from ._parsing import clean_optional_str, parse_bool_flag
from .activities import reconcile_activities_against_components, reconcile_component_modes

COMPONENT_TABLE_COLUMNS = [
    "component",
    "mode",
    "watts",
    "is_default",
    "is_eclipse",
    "notes",
    "_orig_component",
    "_orig_mode",
]


@dataclass(frozen=True)
class ComponentTableResolution:
    """Validated component specs, reconciled activities, rename map, and normalized table."""

    components: dict[str, ComponentSpec]
    activities: dict[str, ActivityTemplate]
    mode_renames: dict[tuple[str, str], tuple[str, str]]
    normalized_df: pd.DataFrame
    warnings: list[str]


@dataclass(frozen=True)
class NewModeInput:
    """Validated input bundle for appending a new operating mode to an existing component."""

    component_name: str
    mode_name: str
    watts: float
    is_default: bool = False
    is_eclipse: bool = False


def _components_dict_to_dataframe(components: dict[str, ComponentSpec]) -> pd.DataFrame:
    rows = []
    for component_name, component in components.items():
        for mode_name, watts in component.modes.items():
            rows.append(
                {
                    "component": component_name,
                    "mode": mode_name,
                    "watts": float(watts),
                    "is_default": mode_name == component.default_mode,
                    "is_eclipse": component.eclipse_mode is not None and mode_name == component.eclipse_mode,
                    "notes": component.notes,
                    "_orig_component": component_name,
                    "_orig_mode": mode_name,
                }
            )
    if not rows:
        return pd.DataFrame(columns=COMPONENT_TABLE_COLUMNS)
    return pd.DataFrame(rows, columns=COMPONENT_TABLE_COLUMNS)


def components_to_dataframe(spacecraft_cfg: SpacecraftConfig) -> pd.DataFrame:
    """Represent component power modes as a tidy editable table."""
    return _components_dict_to_dataframe(spacecraft_cfg.components)


def _parse_non_negative_watts(raw_val: Any, comp_name: str, mode_name: str, row_num: int) -> float:
    if raw_val is None or isinstance(raw_val, bool) or (not isinstance(raw_val, str) and pd.isna(raw_val)):
        raise ValueError(
            f"Row {row_num} ('{comp_name}' / '{mode_name}'): wattage must be a finite number >= 0."
        )
    try:
        watts = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Row {row_num} ('{comp_name}' / '{mode_name}'): wattage must be a finite number >= 0, got {raw_val!r}."
        ) from exc
    if not math.isfinite(watts) or watts < 0.0:
        raise ValueError(
            f"Row {row_num} ('{comp_name}' / '{mode_name}'): wattage must be finite and >= 0, got {watts}."
        )
    return watts


def _build_components_from_grouped(grouped: dict[str, dict[str, Any]]) -> dict[str, ComponentSpec]:
    components: dict[str, ComponentSpec] = {}
    for comp_name, bucket in grouped.items():
        if len(bucket["defaults"]) > 1:
            raise ValueError(
                f"Component '{comp_name}' has multiple default modes checked "
                f"({', '.join(bucket['defaults'])}); select at most one."
            )
        if len(bucket["eclipses"]) > 1:
            raise ValueError(
                f"Component '{comp_name}' has multiple eclipse modes checked "
                f"({', '.join(bucket['eclipses'])}); select at most one."
            )
        default_mode = bucket["defaults"][0] if bucket["defaults"] else next(iter(bucket["modes"].keys()))
        eclipse_mode = bucket["eclipses"][0] if bucket["eclipses"] else None
        components[comp_name] = ComponentSpec(
            name=comp_name,
            modes=bucket["modes"],
            default_mode=default_mode,
            eclipse_mode=eclipse_mode,
            notes=bucket["notes"],
        )
    return components


def _parse_component_rows(
    df: pd.DataFrame,
) -> tuple[dict[str, ComponentSpec], dict[tuple[str, str], tuple[str, str]]]:
    if df is None or df.empty:
        raise ValueError("Component table cannot be empty; at least one component mode is required.")

    grouped: dict[str, dict[str, Any]] = {}
    orig_claims: dict[tuple[str, str], list[tuple[str, str]]] = {}

    for row_num, (_, row) in enumerate(df.iterrows(), start=1):
        comp_name = clean_optional_str(row.get("component"))
        if not comp_name:
            raise ValueError(f"Row {row_num}: component name cannot be blank.")
        mode_name = clean_optional_str(row.get("mode"))
        if not mode_name:
            raise ValueError(f"Row {row_num} (component '{comp_name}'): mode name cannot be blank.")
        watts = _parse_non_negative_watts(row.get("watts"), comp_name, mode_name, row_num)

        bucket = grouped.setdefault(
            comp_name,
            {"modes": {}, "defaults": [], "eclipses": [], "notes": ""},
        )
        if mode_name in bucket["modes"]:
            raise ValueError(f"Duplicate component/mode row: '{comp_name}' / '{mode_name}'.")
        bucket["modes"][mode_name] = watts

        if parse_bool_flag(row.get("is_default")):
            bucket["defaults"].append(mode_name)
        if parse_bool_flag(row.get("is_eclipse")):
            bucket["eclipses"].append(mode_name)
        row_note = clean_optional_str(row.get("notes"))
        if row_note and not bucket["notes"]:
            bucket["notes"] = row_note

        orig_comp = clean_optional_str(row.get("_orig_component"))
        orig_mode = clean_optional_str(row.get("_orig_mode"))
        if orig_comp and orig_mode:
            orig_claims.setdefault((orig_comp, orig_mode), []).append((comp_name, mode_name))

    components = _build_components_from_grouped(grouped)
    mode_renames = {
        orig_key: targets[0]
        for orig_key, targets in orig_claims.items()
        if len(targets) == 1 and targets[0] != orig_key
    }
    return components, mode_renames


def resolve_component_table_edits(
    df: pd.DataFrame,
    base_spacecraft: SpacecraftConfig,
    active_activities: dict[str, ActivityTemplate] | None = None,
) -> ComponentTableResolution:
    """Validate an edited component table, apply gentle defaults, and reconcile activity references."""
    components, mode_renames = _parse_component_rows(df)
    source_activities = (
        active_activities if active_activities is not None else base_spacecraft.activities
    )
    reconciled_activities, warnings = reconcile_activities_against_components(
        source_activities,
        components,
        mode_renames=mode_renames,
    )

    normalized_df = _components_dict_to_dataframe(components)
    return ComponentTableResolution(
        components=components,
        activities=reconciled_activities,
        mode_renames=mode_renames,
        normalized_df=normalized_df,
        warnings=warnings,
    )


def default_new_component_modes_df() -> pd.DataFrame:
    """Return a starter operating-modes DataFrame for the Add Component dialog."""
    return pd.DataFrame(
        [
            {"mode": "off", "watts": 0.0, "is_default": True, "is_eclipse": False},
            {"mode": "active", "watts": 25.0, "is_default": False, "is_eclipse": False},
        ],
        columns=["mode", "watts", "is_default", "is_eclipse"],
    )


def append_new_component_to_dataframe(
    comp_df: pd.DataFrame,
    *,
    component_name: str,
    notes: str,
    modes_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and append a new component's operating modes to the component table DataFrame."""
    name = clean_optional_str(component_name)
    if not name:
        raise ValueError("Component name cannot be blank.")
    if comp_df is not None and not comp_df.empty and "component" in comp_df.columns:
        existing_components = {clean_optional_str(val) for val in comp_df["component"]}
        if name in existing_components:
            raise ValueError(f"Component '{name}' already exists.")
    if modes_df is None or modes_df.empty:
        raise ValueError("Provide at least one operating mode for the new component.")

    clean_notes = clean_optional_str(notes)
    rows = [
        {
            "component": name,
            "mode": clean_optional_str(row.get("mode")),
            "watts": row.get("watts"),
            "is_default": parse_bool_flag(row.get("is_default")),
            "is_eclipse": parse_bool_flag(row.get("is_eclipse")),
            "notes": clean_notes,
            "_orig_component": "",
            "_orig_mode": "",
        }
        for _, row in modes_df.iterrows()
    ]
    new_rows_df = pd.DataFrame(rows, columns=COMPONENT_TABLE_COLUMNS)
    if comp_df is None or comp_df.empty:
        return new_rows_df
    return pd.concat([comp_df.copy(), new_rows_df], ignore_index=True)


def _parse_mode_watts(raw_val: Any, comp: str, mode: str) -> float:
    if raw_val is None or isinstance(raw_val, bool) or (not isinstance(raw_val, str) and pd.isna(raw_val)):
        raise ValueError(f"Wattage for '{comp}' / '{mode}' must be a finite number >= 0.")
    try:
        watts_f = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Wattage for '{comp}' / '{mode}' must be a finite number >= 0, got {raw_val!r}."
        ) from exc
    if not math.isfinite(watts_f) or watts_f < 0.0:
        raise ValueError(f"Wattage for '{comp}' / '{mode}' must be finite and >= 0, got {watts_f}.")
    return watts_f


def _first_non_empty_note(df: pd.DataFrame, comp_mask: pd.Series) -> str:
    if "notes" not in df.columns:
        return ""
    for raw_note in df.loc[comp_mask, "notes"]:
        cleaned = clean_optional_str(raw_note)
        if cleaned:
            return cleaned
    return ""


def append_mode_to_component_dataframe(
    comp_df: pd.DataFrame,
    mode_spec: NewModeInput,
) -> pd.DataFrame:
    """Validate and append a new operating mode row to an existing component in the table DataFrame."""
    comp = clean_optional_str(mode_spec.component_name)
    if not comp:
        raise ValueError("Component name cannot be blank.")
    if comp_df is None or comp_df.empty or "component" not in comp_df.columns:
        raise ValueError(f"Component '{comp}' does not exist.")

    updated = comp_df.copy()
    comp_mask = updated["component"].map(clean_optional_str) == comp
    if not bool(comp_mask.any()):
        raise ValueError(f"Component '{comp}' does not exist.")

    mode = clean_optional_str(mode_spec.mode_name)
    if not mode:
        raise ValueError("Mode name cannot be blank.")

    existing_modes = {clean_optional_str(val) for val in updated.loc[comp_mask, "mode"]}
    if mode in existing_modes:
        raise ValueError(f"Mode '{mode}' already exists for component '{comp}'.")

    watts_f = _parse_mode_watts(mode_spec.watts, comp, mode)

    if mode_spec.is_default:
        updated.loc[comp_mask, "is_default"] = False
    if mode_spec.is_eclipse:
        updated.loc[comp_mask, "is_eclipse"] = False

    new_row = pd.DataFrame(
        [
            {
                "component": comp,
                "mode": mode,
                "watts": watts_f,
                "is_default": bool(mode_spec.is_default),
                "is_eclipse": bool(mode_spec.is_eclipse),
                "notes": _first_non_empty_note(updated, comp_mask),
                "_orig_component": "",
                "_orig_mode": "",
            }
        ],
        columns=COMPONENT_TABLE_COLUMNS,
    )
    return pd.concat([updated, new_row], ignore_index=True)


def delete_component_from_dataframe(comp_df: pd.DataFrame, *, component_name: str) -> pd.DataFrame:
    """Remove all rows for ``component_name`` from ``comp_df``, preserving at least one component."""
    target = str(component_name).strip()
    if not target:
        raise ValueError("Select a component to delete.")
    if comp_df is None or comp_df.empty:
        raise ValueError("Component table is already empty.")
    comp_series = comp_df["component"].astype(str).str.strip()
    if not (comp_series == target).any():
        raise ValueError(f"Component '{target}' was not found.")
    remaining = comp_df.loc[comp_series != target].reset_index(drop=True)
    if remaining.empty:
        raise ValueError("Cannot delete the last remaining spacecraft component.")
    return remaining


def delete_mode_from_dataframe(
    comp_df: pd.DataFrame,
    *,
    component_name: str,
    mode_name: str,
) -> pd.DataFrame:
    """Remove one ``(component_name, mode_name)`` row, requiring the component to keep >= 1 mode."""
    target_comp = str(component_name).strip()
    target_mode = str(mode_name).strip()
    if not target_comp or not target_mode:
        raise ValueError("Select both a component and a mode to delete.")
    if comp_df is None or comp_df.empty:
        raise ValueError("Component table is already empty.")
    comp_series = comp_df["component"].astype(str).str.strip()
    mode_series = comp_df["mode"].astype(str).str.strip()
    comp_mask = comp_series == target_comp
    row_mask = comp_mask & (mode_series == target_mode)
    if not row_mask.any():
        raise ValueError(f"Mode '{target_mode}' was not found on component '{target_comp}'.")
    if int(comp_mask.sum()) <= 1:
        raise ValueError(
            f"Component '{target_comp}' only has one mode; delete the component instead."
        )
    return comp_df.loc[~row_mask].reset_index(drop=True)


def reconcile_scenario_component_refs(
    scenario: ScenarioConfig,
    resolution: ComponentTableResolution,
) -> tuple[ScenarioConfig, list[str]]:
    """Reconcile scenario default modes, custom activities, and event overrides against component edits."""
    new_default_modes, extra_warnings = reconcile_component_modes(
        scenario.default_component_modes,
        resolution.components,
        resolution.mode_renames,
        "Scenario default_component_modes",
    )

    new_activities: dict[str, ActivityTemplate] = {}
    for act_name, act in scenario.activities.items():
        new_modes, warnings = reconcile_component_modes(
            act.component_modes,
            resolution.components,
            resolution.mode_renames,
            f"Scenario activity '{act_name}'",
        )
        extra_warnings.extend(warnings)
        new_activities[act_name] = dataclasses.replace(act, component_modes=new_modes)

    new_events: list[ScheduledEvent] = []
    for idx, event in enumerate(scenario.events):
        new_modes, warnings = reconcile_component_modes(
            event.component_modes,
            resolution.components,
            resolution.mode_renames,
            f"Event #{idx + 1} ('{event.label or event.activity}')",
        )
        extra_warnings.extend(warnings)
        new_events.append(dataclasses.replace(event, component_modes=new_modes))

    updated_scenario = dataclasses.replace(
        scenario,
        default_component_modes=new_default_modes,
        activities=new_activities,
        events=new_events,
    )
    return updated_scenario, extra_warnings


def dataframe_to_component_overrides(df: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Extract edited component wattage overrides mapping ``(component, mode)`` to Watts."""
    overrides: dict[tuple[str, str], float] = {}
    if df is None or df.empty:
        return overrides
    for _, row in df.iterrows():
        component_name = str(row["component"])
        mode_name = str(row["mode"])
        watts = float(row["watts"]) if not pd.isna(row["watts"]) else 0.0
        if not math.isfinite(watts):
            raise ValueError(f"Component '{component_name}' mode '{mode_name}' wattage must be finite.")
        overrides[(component_name, mode_name)] = max(0.0, watts)
    return overrides
