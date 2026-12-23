"""Frontend syntax, security, and Node VM behavioral tests for the Studio CCv2 bundle."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from basanova._studio_component import load_studio_core_js, load_studio_css, load_studio_html
from basanova.models import ScenarioConfig, SpacecraftConfig
from basanova.studio_compiler import compute_orbit_lighting_bands
from basanova.studio_seed import build_studio_workspace


def test_studio_assets_security_and_ccv2_conventions(project_root: Path) -> None:
    """Ensure zero .innerHTML usage, zero legacy v1 Streamlit globals, and non-empty bundled assets."""
    assert "data-role=\"root\"" in load_studio_html()
    assert "--st-primary-color" in load_studio_css()

    js_dir = project_root / "src" / "basanova" / "assets" / "studio" / "js"
    js_files = sorted(js_dir.glob("*.js"))
    assert len(js_files) >= 5
    for js_file in js_files:
        text = js_file.read_text(encoding="utf-8")
        assert ".innerHTML" not in text, f"Forbidden .innerHTML in {js_file.name}"
        assert "Streamlit.setComponentValue" not in text, f"Forbidden v1 API in {js_file.name}"
        assert "postMessage(" not in text, f"Forbidden v1 postMessage in {js_file.name}"


def test_studio_js_syntax_with_node(tmp_path: Path) -> None:
    """Parse assembled studio JavaScript bundle with ``node --check``."""
    node_exe = shutil.which("node")
    if node_exe is None:
        pytest.skip("node executable not available on PATH")
    js_file = tmp_path / "studio_bundle.js"
    js_file.write_text(load_studio_core_js(), encoding="utf-8")
    proc = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Studio JS syntax check failed: {proc.stderr}"


_STUDIO_HARNESS_JS = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const code = fs.readFileSync(process.argv[2], "utf8");
const initPayload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

class FakeClassList {
  constructor() { this.set = new Set(); }
  add(c) { this.set.add(c); }
  remove(c) { this.set.delete(c); }
  toggle(c, force) {
    if (force === undefined) {
      if (this.set.has(c)) this.set.delete(c); else this.set.add(c);
    } else if (force) this.set.add(c); else this.set.delete(c);
  }
  contains(c) { return this.set.has(c); }
}

class FakeEl {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.children = [];
    this.listeners = {};
    this.className = "";
    this.textContent = "";
    this.value = "";
    this.checked = false;
    this.disabled = false;
    this.classList = new FakeClassList();
    this.style = {};
  }
  get firstChild() { return this.children[0] || null; }
  appendChild(ch) { this.children.push(ch); return ch; }
  removeChild(ch) { this.children = this.children.filter((x) => x !== ch); }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k === "data-role") this._role = String(v);
  }
  getAttribute(k) { return this.attrs[k] || null; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  removeEventListener(ev, fn) {
    if (!this.listeners[ev]) return;
    this.listeners[ev] = this.listeners[ev].filter((x) => x !== fn);
  }
  click() { (this.listeners.click || []).forEach((fn) => fn({ preventDefault() {}, stopPropagation() {} })); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    const out = [];
    const roleMatch = sel.match(/^\[data-role="([^"]+)"\]$/);
    const attrMatch = sel.match(/^\[([a-z-]+)\]$/);
    const walk = (n) => {
      for (const ch of n.children || []) {
        if (roleMatch && ch.attrs && ch.attrs["data-role"] === roleMatch[1]) out.push(ch);
        else if (attrMatch && ch.attrs && attrMatch[1] in ch.attrs) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  getBoundingClientRect() { return { left: 0, width: 600, height: 40 }; }
}

const parent = new FakeEl("div");
const root = new FakeEl("div");
root.setAttribute("data-role", "root");
parent.appendChild(root);

const roleNodes = {};
for (const role of [
  "validation-pill", "dirty-pill", "validation-banner", "btn-apply", "btn-reset-draft",
  "btn-add-comp", "pool-search", "pool-body", "center-rts", "center-ats", "mini-strip",
  "inspector-body", "output-body", "drawer-backdrop", "comp-drawer", "toast",
]) {
  const el = new FakeEl(role === "pool-search" ? "input" : "div");
  el.setAttribute("data-role", role);
  root.appendChild(el);
  roleNodes[role] = el;
}
for (const v of ["rts", "ats"]) {
  const b = new FakeEl("button");
  b.setAttribute("data-view", v);
  root.appendChild(b);
}
for (const t of ["inspector", "output"]) {
  const b = new FakeEl("button");
  b.setAttribute("data-rtab", t);
  root.appendChild(b);
}

const emittedState = {};
const emittedTriggers = {};
const sandbox = {
  document: {
    createElement: (t) => new FakeEl(t),
    createTextNode: (txt) => ({ nodeType: 3, textContent: String(txt) }),
  },
  console, Math, Number, String, JSON, Date, Array, Object, Set, parseInt, parseFloat, isFinite,
  setTimeout: () => 1,
  clearTimeout: () => {},
};
vm.runInNewContext(code, sandbox);

const cleanup = sandbox.mountStudio({
  data: initPayload,
  parentElement: parent,
  setStateValue: (k, v) => { emittedState[k] = v; },
  setTriggerValue: (k, v) => { emittedTriggers[k] = v; },
});
assert.equal(typeof cleanup, "function");
const ctrl = parent.__basanovaStudio;
assert.ok(ctrl);
assert.equal(roleNodes["validation-pill"].textContent, "0 errors");
assert.equal(roleNodes["btn-apply"].disabled, false);

// Duration parser supports seconds, minutes, and HH:MM:SS
assert.equal(sandbox.parseDurationInput("00:02:30"), 150);
assert.equal(sandbox.parseDurationInput("2.5m"), 150);
assert.equal(sandbox.parseDurationInput("45s"), 45);
assert.equal(sandbox.parseDurationInput("02:00"), 120);
assert.equal(sandbox.parseDurationInput("bad"), null);

// Multi-step easy preset groups into ImagingPass + DownlinkPass + EnterSunSafe
assert.ok(ctrl.state.workspace.macros.some((m) => m.name === "ImagingPass"));
assert.ok(ctrl.state.workspace.macros.some((m) => m.name === "DownlinkPass"));

// Add a custom component & command via drawer API
ctrl.openComponentDrawer(null);
ctrl.state.drawerDraft.name = "StarImager";
ctrl.state.drawerDraft.subsystem = "Payload";
ctrl.state.drawerDraft.apid = 650;
ctrl.state.drawerDraft.commands.push({
  id: "snap",
  name: "Snap",
  parameters: [{ name: "gain", type: "float", unit: "dB", default: 2, min: 0, max: 10 }],
  powerEffect: { baseWatts: 12, scaleParam: "gain", wattsPerUnit: 1, durationSec: 60 },
  pointingEffect: null,
});
ctrl.saveComponentDrawer();
const newComp = ctrl.state.workspace.components.find((c) => c.name === "StarImager");
assert.ok(newComp);

// Insert step referencing the new component and verify cumulative T+ math
ctrl.insertCommandStep(newComp.id, "snap");
const macro = ctrl.state.workspace.macros.find((m) => m.id === ctrl.state.workspace.activeMacroId);
macro.steps[macro.steps.length - 1].delaySec = 15;
ctrl.render();
const seqText = ctrl.computeOutputText("seq");
assert.ok(seqText.includes("StarImager.Snap"));
const jsonText = ctrl.computeOutputText("json");
assert.ok(JSON.parse(jsonText).components.some((c) => c.name === "StarImager"));
const yamlText = ctrl.computeOutputText("yaml");
assert.ok(yamlText.includes(newComp.id));
assert.ok(yamlText.includes("activities:"));
assert.ok(yamlText.includes("activity:"));

// Cycle guard blocks self-nesting
const prevLen = macro.steps.length;
ctrl.insertMacroStep(macro.id);
assert.equal(macro.steps.length, prevLen);

// Deleting referenced component raises hard error and blocks Apply & Simulate
ctrl.deleteComponent(newComp.id);
assert.equal(roleNodes["btn-apply"].disabled, true);
assert.equal(ctrl.applyAndSimulate(), false);

// Removing broken step clears error and enables Apply & Simulate
const brokenStep = macro.steps[macro.steps.length - 1];
ctrl.deleteStep(macro.id, brokenStep.stepId);
assert.equal(roleNodes["btn-apply"].disabled, false);
assert.equal(ctrl.applyAndSimulate(), true);
assert.ok(emittedState.workspace_json);
assert.ok(emittedTriggers.apply_ts);

cleanup();
assert.equal(parent.__basanovaStudio, undefined);
"""


def test_studio_behavioral_harness_in_node(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Mount the studio JS bundle in Node VM and verify CRUD, cycle guard, validation blocking, and apply."""
    node_exe = shutil.which("node")
    if node_exe is None:
        pytest.skip("node executable not available on PATH")

    scen = load_preset("easy")
    ws = build_studio_workspace(spacecraft_cfg, scen)
    payload = {
        "presetKey": "easy",
        "presetRevision": 1,
        "workspace": ws.to_dict(),
        "orbitContext": compute_orbit_lighting_bands(scen.orbit),
    }

    js_file = tmp_path / "studio_core.js"
    data_file = tmp_path / "studio_data.json"
    harness_file = tmp_path / "studio_harness.js"
    js_file.write_text(load_studio_core_js(), encoding="utf-8")
    data_file.write_text(json.dumps(payload), encoding="utf-8")
    harness_file.write_text(_STUDIO_HARNESS_JS, encoding="utf-8")

    proc = subprocess.run(
        [node_exe, str(harness_file), str(js_file), str(data_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Studio Node harness failed:\n{proc.stderr}\n{proc.stdout}"
