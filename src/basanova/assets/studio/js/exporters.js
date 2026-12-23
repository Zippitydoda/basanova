/* Client-side live exporters: Studio JSON, Flight .seq, and B.A.S.A. Nova YAML. */

function parseUtcEpochMs(epochUtc) {
  const parsed = Date.parse(String(epochUtc || "2026-01-01T00:00:00Z"));
  return Number.isFinite(parsed) ? parsed : Date.UTC(2026, 0, 1, 0, 0, 0);
}

function formatUtcOffset(epochUtc, offsetSec) {
  const dt = new Date(parseUtcEpochMs(epochUtc) + Math.round((Number(offsetSec) || 0) * 1000));
  return dt.toISOString().replace(/\.\d{3}Z$/, "Z");
}

function buildStudioJsonText(ws) {
  return JSON.stringify(ws, null, 2);
}

function buildFlightSeqText(ws, orbitCtx) {
  const compMap = getCompMap(ws);
  const macroMap = getMacroMap(ws);
  const periodSec = Number((orbitCtx && orbitCtx.periodSec) || 5676);
  const numOrbits = Number((orbitCtx && orbitCtx.numOrbits) || 1);
  const lines = [
    "# B.A.S.A. Nova Flight Sequence Export (.seq)",
    "# Epoch UTC: " + (ws.epochUtc || "2026-01-01T00:00:00Z"),
    "# Orbital Period: " + (periodSec / 60).toFixed(2) + " min | Orbits: " + numOrbits,
    "",
    "## RTS MACROS",
  ];

  (ws.macros || []).forEach((m) => {
    lines.push("MACRO " + m.name + " (id=" + m.id + ")");
    if (m.triggerNotes) lines.push("  # Trigger: " + m.triggerNotes);
    let elapsed = 0;
    (m.steps || []).forEach((step) => {
      elapsed += Math.max(0, Number(step.delaySec) || 0);
      const stamp = "R+" + fmtHms(elapsed);
      if (step.kind === "macro") {
        const sub = macroMap[step.subMacroId];
        lines.push("  " + stamp + " [MACRO] CALL " + (sub ? sub.name : step.subMacroId) + "()");
        return;
      }
      const comp = compMap[step.componentId];
      if (!comp) {
        lines.push("  " + stamp + " [ERROR] MISSING_COMPONENT " + (step.componentId || ""));
        return;
      }
      const cmd = getCmdById(comp, step.commandId);
      const cmdName = cmd ? cmd.name : step.commandId;
      const args = step.args || {};
      const argStr = Object.keys(args)
        .map((k) => k + "=" + JSON.stringify(args[k]))
        .join(", ");
      const apidStr = String(comp.apid || 0).padStart(3, "0");
      lines.push(
        "  " + stamp + " [APID " + apidStr + "] " + comp.subsystem + "." + comp.name + "." + cmdName + "(" + argStr + ")"
      );
    });
    lines.push("END MACRO");
    lines.push("");
  });

  lines.push("## ATS TIMELINE");
  (ws.placements || []).forEach((plc) => {
    if (!plc.enabled) return;
    const m = macroMap[plc.macroId];
    if (!m) return;
    expandPlacementTimes(plc, orbitCtx).forEach((f) => {
      lines.push(
        formatUtcOffset(ws.epochUtc, f.t) + "  EXEC_RTS " + m.name + "  # " + (plc.label || m.name)
      );
    });
  });

  return lines.join("\n") + "\n";
}

function buildBasanovaYamlText(ws, orbitCtx) {
  const macroMap = getMacroMap(ws);
  const compMap = getCompMap(ws);
  const lines = [
    "# B.A.S.A. Nova Export (YAML preview)",
    "components:",
  ];
  (ws.components || []).forEach((c) => {
    lines.push("  " + c.id + ":");
    lines.push("    subsystem: " + JSON.stringify(c.subsystem));
    lines.push("    apid: " + (c.apid || 0));
    lines.push("    idle_watts: " + (Number(c.idleWatts) || 0));
    if (c.eclipseWatts !== null && c.eclipseWatts !== undefined) {
      lines.push("    eclipse_watts: " + Number(c.eclipseWatts));
    }
  });
  lines.push("");
  lines.push("orbit:");
  lines.push("  altitude_km: " + Number((orbitCtx && orbitCtx.altitudeKm) || 500));
  lines.push("  num_orbits: " + Number((orbitCtx && orbitCtx.numOrbits) || 1));
  lines.push("");
  lines.push("activities:");
  (ws.macros || []).forEach((m) => {
    lines.push("  " + m.name + ":");
    lines.push("    pointing: \"sun\"");
    lines.push("    boresight: \"panel\"");
    lines.push("    description: " + JSON.stringify(m.description || "Studio macro"));
  });
  lines.push("");
  lines.push("events:");
  (ws.placements || []).forEach((plc) => {
    if (!plc.enabled) return;
    const m = macroMap[plc.macroId];
    if (!m) return;
    const dur = computeMacroDurationSec(m, compMap, macroMap);
    lines.push("  - activity: " + JSON.stringify(m.name));
    lines.push("    orbit: " + JSON.stringify(plc.orbit));
    lines.push("    start_min: " + (Number(plc.startSec || 0) / 60).toFixed(2));
    lines.push("    duration_min: " + (dur / 60).toFixed(2));
    lines.push("    label: " + JSON.stringify(plc.label || m.name));
  });
  return lines.join("\n") + "\n";
}

function triggerDownload(filename, content, mime) {
  try {
    if (typeof Blob === "undefined" || typeof URL === "undefined") return false;
    const blob = new Blob([content], { type: mime || "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.setAttribute("href", url);
    a.setAttribute("download", filename);
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 500);
    return true;
  } catch (_err) {
    return false;
  }
}

function copyText(text, onDone) {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(
        () => onDone(true),
        () => onDone(false)
      );
      return;
    }
  } catch (_err) {
    // Fall through.
  }
  onDone(false);
}
