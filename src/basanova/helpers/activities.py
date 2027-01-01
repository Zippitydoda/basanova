"""Pure-Python helpers for spacecraft activity templates, summaries, and component reconciliation."""

from __future__ import annotations

import dataclasses
import math

import pandas as pd

from ..models import (
    VALID_BORESIGHTS,
    VALID_POINTING_MODES,
    ActivityTemplate,
    ComponentSpec,
)
from ..telemetry_utils import normalize_color_value, pick_contrasting_activity_color

ACTIVITY_SUMMARY_COLUMNS = [
    "Activity",
    "Pointing",
    "Boresight",
    "Off-sun (°)",
    "Component overrides",
    "Sunlit load (W)",
    "Eclipse load (W)",
    "Description",
]


def reconcile_component_modes(
    component_modes: dict[str, str],
    components: dict[str, ComponentSpec],
    mode_renames: dict[tuple[str, str], tuple[str, str]],
    context_label: str,
) -> tuple[dict[str, str], list[str]]:
    """Map renamed component/mode references and prune any missing references with warnings."""
    updated: dict[str, str] = {}
    warnings: list[str] = []
    for comp_name, mode_name in component_modes.items():
        target_comp, target_mode = mode_renames.get((comp_name, mode_name), (comp_name, mode_name))
        if target_comp in components and target_mode in components[target_comp].modes:
            updated[target_comp] = target_mode
        else:
            warnings.append(
                f"{context_label}: pruned reference to missing component mode '{comp_name}.{mode_name}'."
            )
    return updated, warnings


def reconcile_activities_against_components(
    activities: dict[str, ActivityTemplate],
    components: dict[str, ComponentSpec],
    mode_renames: dict[tuple[str, str], tuple[str, str]] | None = None,
) -> tuple[dict[str, ActivityTemplate], list[str]]:
    """Reconcile activity component-mode overrides against components and optional renames."""
    renames = mode_renames or {}
    reconciled_activities: dict[str, ActivityTemplate] = {}
    warnings: list[str] = []
    for act_name, act in activities.items():
        new_modes, act_warnings = reconcile_component_modes(
            act.component_modes,
            components,
            renames,
            f"Activity '{act_name}'",
        )
        warnings.extend(act_warnings)
        reconciled_activities[act_name] = dataclasses.replace(act, component_modes=new_modes)
    return reconciled_activities, warnings


def activities_to_summary_dataframe(
    activities: dict[str, ActivityTemplate],
    components: dict[str, ComponentSpec],
) -> pd.DataFrame:
    """Build a summary table of activity definitions with sunlit and eclipse bus loads."""
    rows = []
    for act_name, act in activities.items():
        overrides = (
            ", ".join(f"{comp_name}: {mode_name}" for comp_name, mode_name in act.component_modes.items())
            if act.component_modes
            else "—"
        )
        sunlit_w = sum(
            comp.power_for_mode(act.component_modes.get(comp.name, comp.default_mode))
            for comp in components.values()
        )
        eclipse_w = sum(
            comp.power_for_mode(
                act.component_modes.get(comp.name, comp.eclipse_mode or comp.default_mode)
            )
            for comp in components.values()
        )
        rows.append(
            {
                "Activity": act_name,
                "Pointing": act.pointing,
                "Boresight": act.boresight,
                "Off-sun (°)": float(act.off_sun_deg),
                "Component overrides": overrides,
                "Sunlit load (W)": round(sunlit_w, 1),
                "Eclipse load (W)": round(eclipse_w, 1),
                "Description": act.description,
            }
        )
    if not rows:
        return pd.DataFrame(columns=ACTIVITY_SUMMARY_COLUMNS)
    return pd.DataFrame(rows, columns=ACTIVITY_SUMMARY_COLUMNS)


def _validate_activity_template(
    template: ActivityTemplate,
    components: dict[str, ComponentSpec],
) -> ActivityTemplate:
    new_name = template.name.strip()
    if not new_name:
        raise ValueError("Activity name cannot be blank.")
    if template.pointing not in VALID_POINTING_MODES:
        valid = ", ".join(sorted(VALID_POINTING_MODES))
        raise ValueError(
            f"Activity '{new_name}' has invalid pointing '{template.pointing}'; expected one of [{valid}]."
        )
    if template.boresight not in VALID_BORESIGHTS:
        valid = ", ".join(sorted(VALID_BORESIGHTS))
        raise ValueError(
            f"Activity '{new_name}' has invalid boresight '{template.boresight}'; expected one of [{valid}]."
        )
    if isinstance(template.off_sun_deg, bool) or not math.isfinite(float(template.off_sun_deg)):
        raise ValueError(f"Activity '{new_name}' off_sun_deg must be a finite number.")

    clean_modes: dict[str, str] = {}
    for comp_name, mode_name in template.component_modes.items():
        if comp_name not in components:
            raise ValueError(f"Activity '{new_name}' references unknown component '{comp_name}'.")
        if mode_name not in components[comp_name].modes:
            valid_modes = ", ".join(sorted(components[comp_name].modes))
            raise ValueError(
                f"Activity '{new_name}' references unknown mode '{mode_name}' for component "
                f"'{comp_name}'; valid modes: [{valid_modes}]."
            )
        clean_modes[comp_name] = mode_name

    return ActivityTemplate(
        name=new_name,
        pointing=template.pointing,
        boresight=template.boresight,
        component_modes=clean_modes,
        off_sun_deg=float(template.off_sun_deg),
        description=template.description.strip(),
        color=normalize_color_value(template.color),
    )


def upsert_activity_template(
    activities: dict[str, ActivityTemplate],
    components: dict[str, ComponentSpec],
    *,
    original_name: str | None,
    template: ActivityTemplate,
) -> dict[str, ActivityTemplate]:
    """Validate and create, update, or rename an ActivityTemplate while preserving dict order."""
    clean_template = _validate_activity_template(template, components)
    new_name = clean_template.name

    if original_name is not None and original_name not in activities:
        raise ValueError(f"Activity '{original_name}' does not exist.")
    if (original_name is None or new_name != original_name) and new_name in activities:
        raise ValueError(f"Activity '{new_name}' already exists.")

    if original_name is None:
        if clean_template.color is None:
            used_colors = [a.color for a in activities.values() if a.color]
            clean_template = dataclasses.replace(
                clean_template,
                color=pick_contrasting_activity_color(used_colors),
            )
        return {**activities, new_name: clean_template}

    if clean_template.color is None and activities[original_name].color is not None:
        clean_template = dataclasses.replace(
            clean_template,
            color=activities[original_name].color,
        )

    updated: dict[str, ActivityTemplate] = {}
    for existing_name, existing_act in activities.items():
        if existing_name == original_name:
            updated[new_name] = clean_template
        else:
            updated[existing_name] = existing_act
    return updated


def delete_activity_template(
    activities: dict[str, ActivityTemplate],
    name: str,
    *,
    protected_names: set[str] | None = None,
) -> dict[str, ActivityTemplate]:
    """Delete an ActivityTemplate by name, rejecting missing or protected activities."""
    if protected_names and name in protected_names:
        raise ValueError(f"Activity '{name}' is protected and cannot be deleted.")
    if name not in activities:
        raise ValueError(f"Activity '{name}' does not exist.")
    return {act_name: act for act_name, act in activities.items() if act_name != name}
