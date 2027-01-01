"""Unit tests for activity template summary, upsert/delete, and color reconciliation helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pandas")

# pylint: disable=wrong-import-position
from basanova.helpers.activities import (
    ACTIVITY_SUMMARY_COLUMNS,
    activities_to_summary_dataframe,
    delete_activity_template,
    reconcile_activities_against_components,
    upsert_activity_template,
)
from basanova.helpers.components import (
    components_to_dataframe,
    resolve_component_table_edits,
)
from basanova.helpers.configs import (
    BusOverrides,
    apply_bus_overrides,
    spacecraft_to_yaml,
)
from basanova.models import (
    ActivityTemplate,
    ComponentSpec,
    SpacecraftConfig,
    load_spacecraft,
)
from basanova.telemetry_utils import ACTIVITY_COLORS
# pylint: enable=wrong-import-position


def test_activities_to_summary_dataframe_loads_and_formatting() -> None:
    """Verify summary DataFrame columns, override formatting, and sunlit/eclipse wattage totals."""
    components = {
        "bus": ComponentSpec(
            name="bus",
            modes={"nominal": 12.34, "safe": 5.0},
            default_mode="nominal",
        ),
        "heaters": ComponentSpec(
            name="heaters",
            modes={"off": 0.0, "low": 8.22, "high": 20.0},
            default_mode="off",
            eclipse_mode="low",
        ),
        "camera": ComponentSpec(
            name="camera",
            modes={"off": 0.0, "high": 35.11},
            default_mode="off",
        ),
    }
    activities = {
        "charging": ActivityTemplate(
            name="charging",
            pointing="sun",
            boresight="panel",
            off_sun_deg=0.0,
            component_modes={},
            description="Nominal sun-pointing charge",
        ),
        "imaging": ActivityTemplate(
            name="imaging",
            pointing="nadir",
            boresight="camera",
            off_sun_deg=12.5,
            component_modes={"camera": "high", "heaters": "high"},
            description="High-power imaging with active thermal",
        ),
    }

    summary_df = activities_to_summary_dataframe(activities, components)
    expected_cols = [
        "Activity", "Pointing", "Boresight", "Off-sun (°)",
        "Component overrides", "Sunlit load (W)", "Eclipse load (W)", "Description",
    ]
    assert list(summary_df.columns) == ACTIVITY_SUMMARY_COLUMNS == expected_cols
    assert len(summary_df) == 2

    charge_row = summary_df.iloc[0]
    assert charge_row["Activity"] == "charging"
    assert charge_row["Pointing"] == "sun"
    assert charge_row["Boresight"] == "panel"
    assert charge_row["Off-sun (°)"] == pytest.approx(0.0)
    assert charge_row["Component overrides"] == "—"
    assert charge_row["Sunlit load (W)"] == pytest.approx(12.3)
    assert charge_row["Eclipse load (W)"] == pytest.approx(20.6)
    assert charge_row["Description"] == "Nominal sun-pointing charge"

    img_row = summary_df.iloc[1]
    assert img_row["Activity"] == "imaging"
    assert img_row["Off-sun (°)"] == pytest.approx(12.5)
    assert img_row["Component overrides"] == "camera: high, heaters: high"
    # Overriding heaters to high applies in both sunlit and eclipse
    assert img_row["Sunlit load (W)"] == pytest.approx(67.5)
    assert img_row["Eclipse load (W)"] == pytest.approx(67.5)

    empty_df = activities_to_summary_dataframe({}, components)
    assert empty_df.empty
    assert list(empty_df.columns) == ACTIVITY_SUMMARY_COLUMNS


def test_reconcile_activities_against_components_and_active_activities(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Reconcile custom activities on component renames/deletes and via resolve_component_table_edits."""
    custom_activities = dict(spacecraft_cfg.activities)
    custom_activities["beacon_pass"] = ActivityTemplate(
        name="beacon_pass",
        pointing="nadir",
        boresight="antenna",
        component_modes={"radio": "high", "aux_sensor": "on"},
        description="Custom activity referencing custom hardware",
    )

    # Reconciling against reset/base spacecraft components prunes missing aux_sensor.on
    reconciled, warnings = reconcile_activities_against_components(
        custom_activities,
        spacecraft_cfg.components,
    )
    assert reconciled["beacon_pass"].component_modes == {"radio": "high"}
    assert len(warnings) == 1
    assert "beacon_pass" in warnings[0]
    assert "aux_sensor.on" in warnings[0]

    # Reconciling with mode_renames remaps valid pairs and prunes missing ones
    df = components_to_dataframe(spacecraft_cfg)
    df.loc[(df["component"] == "radio") & (df["mode"] == "high"), "mode"] = "tx_high"

    res = resolve_component_table_edits(
        df,
        spacecraft_cfg,
        active_activities=custom_activities,
    )
    assert "beacon_pass" in res.activities
    assert res.activities["beacon_pass"].component_modes == {"radio": "tx_high"}
    assert res.activities["downlinking"].component_modes["radio"] == "tx_high"
    assert len(res.warnings) == 1
    assert "aux_sensor.on" in res.warnings[0]

    # Resulting spacecraft passes full validation
    updated_sc = apply_bus_overrides(
        spacecraft_cfg,
        BusOverrides(components_override=res.components, activities_override=res.activities),
    )
    assert updated_sc.activities["beacon_pass"].component_modes == {"radio": "tx_high"}


def test_upsert_activity_template_create_edit_rename_and_errors(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Verify activity upsert handles create, in-place edit/rename, order preservation, and validation."""
    base_acts = dict(spacecraft_cfg.activities)
    orig_order = list(base_acts.keys())

    # Create appends at the end and strips name/description whitespace
    created = upsert_activity_template(
        base_acts,
        spacecraft_cfg.components,
        original_name=None,
        template=ActivityTemplate(
            name="  thermal_safe  ",
            pointing="off_sun",
            boresight="panel",
            off_sun_deg=20.0,
            component_modes={"heaters": "low"},
            description="  Thermal relief  ",
        ),
    )
    assert list(created.keys()) == orig_order + ["thermal_safe"]
    assert created["thermal_safe"].name == "thermal_safe"
    assert created["thermal_safe"].description == "Thermal relief"
    assert "thermal_safe" not in base_acts  # input dict not mutated

    # Edit in place preserves exact dict insertion order
    edited = upsert_activity_template(
        created,
        spacecraft_cfg.components,
        original_name="imaging",
        template=ActivityTemplate(
            name="imaging",
            pointing="ground_target",
            boresight="camera",
            off_sun_deg=5.0,
            component_modes={"camera": "high"},
            description="Updated imaging",
        ),
    )
    assert list(edited.keys()) == list(created.keys())
    assert edited["imaging"].pointing == "ground_target"
    assert edited["imaging"].off_sun_deg == pytest.approx(5.0)

    # Rename in place preserves slot position
    img_idx = list(edited.keys()).index("imaging")
    renamed = upsert_activity_template(
        edited,
        spacecraft_cfg.components,
        original_name="imaging",
        template=ActivityTemplate(
            name="hi_res_imaging",
            pointing="nadir",
            boresight="camera",
            off_sun_deg=0.0,
            component_modes={"camera": "high"},
            description="Renamed imaging",
        ),
    )
    expected_keys = list(edited.keys())
    expected_keys[img_idx] = "hi_res_imaging"
    assert list(renamed.keys()) == expected_keys
    assert "imaging" not in renamed
    assert renamed["hi_res_imaging"].name == "hi_res_imaging"

    # Validation errors
    with pytest.raises(ValueError, match="blank"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="   "),
        )
    with pytest.raises(ValueError, match="invalid pointing"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="bad_pt", pointing="zenith"),
        )
    with pytest.raises(ValueError, match="invalid boresight"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="bad_bs", boresight="thruster"),
        )
    for bad_off_sun in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="off_sun_deg"):
            upsert_activity_template(
                base_acts,
                spacecraft_cfg.components,
                original_name=None,
                template=ActivityTemplate(name="bad_ang", off_sun_deg=bad_off_sun),
            )
    with pytest.raises(ValueError, match="unknown component"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="bad_comp", component_modes={"lidar": "on"}),
        )
    with pytest.raises(ValueError, match="unknown mode"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="bad_mode", component_modes={"camera": "turbo"}),
        )
    with pytest.raises(ValueError, match="already exists"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="imaging"),
        )
    with pytest.raises(ValueError, match="already exists"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name="imaging",
            template=ActivityTemplate(name="downlinking"),
        )
    with pytest.raises(ValueError, match="does not exist"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name="nonexistent",
            template=ActivityTemplate(name="new_name"),
        )


def test_delete_activity_template_normal_and_protected(spacecraft_cfg: SpacecraftConfig) -> None:
    """Delete removes unprotected activities and rejects protected or missing names."""
    base_acts = dict(spacecraft_cfg.activities)

    after_delete = delete_activity_template(
        base_acts,
        "processing",
        protected_names={"charging"},
    )
    assert "processing" not in after_delete
    assert "processing" in base_acts  # input dict not mutated
    assert list(after_delete.keys()) == [k for k in base_acts if k != "processing"]

    with pytest.raises(ValueError, match="protected"):
        delete_activity_template(
            base_acts,
            "charging",
            protected_names={"charging"},
        )

    with pytest.raises(ValueError, match="does not exist"):
        delete_activity_template(base_acts, "missing_activity")


def test_upsert_activity_auto_color_preservation_and_yaml_roundtrip(
    spacecraft_cfg: SpacecraftConfig,
    tmp_path: Path,
) -> None:
    """New activities auto-assign high-contrast colors, edits preserve them, and YAML round-trips."""
    created = upsert_activity_template(
        dict(spacecraft_cfg.activities),
        spacecraft_cfg.components,
        original_name=None,
        template=ActivityTemplate(name="custom_scan", pointing="nadir", boresight="camera"),
    )
    color1 = created["custom_scan"].color
    assert isinstance(color1, str) and color1.startswith("#") and len(color1) == 7
    forbidden = {c.lower() for c in ACTIVITY_COLORS.values()} | {"#eab308", "#facc15", "#94a3b8", "#64748b"}
    assert color1.lower() not in forbidden

    created2 = upsert_activity_template(
        created,
        spacecraft_cfg.components,
        original_name=None,
        template=ActivityTemplate(name="custom_relay", pointing="nadir", boresight="antenna"),
    )
    assert created2["custom_relay"].color != color1

    renamed = upsert_activity_template(
        created2,
        spacecraft_cfg.components,
        original_name="custom_scan",
        template=ActivityTemplate(name="custom_scan_v2", pointing="sun", boresight="panel"),
    )
    assert renamed["custom_scan_v2"].color == color1

    updated_sc = apply_bus_overrides(spacecraft_cfg, BusOverrides(activities_override=renamed))
    out_file = tmp_path / "spacecraft_color.yaml"
    out_file.write_text(spacecraft_to_yaml(updated_sc), encoding="utf-8")
    reloaded = load_spacecraft(out_file)
    assert reloaded.activities["custom_scan_v2"].color == color1
