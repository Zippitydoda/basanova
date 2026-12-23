/* State store, DOM helpers, live validation, cycle detection, and T+ math. */

const DEFAULT_SUBSYSTEMS = ["ADCS", "CDH", "Power", "Payload", "Comms", "Thermal", "Custom"];

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function makeEl(tag, attrs, children) {
  const node = document.createElement(tag);
  if (attrs) {
    Object.keys(attrs).forEach((k) => {
      const val = attrs[k];
      if (val === undefined || val === null || val === false) return;
      if (k === "className") {
        node.className = String(val);
      } else if (k === "text") {
        node.textContent = String(val);
      } else if (k === "value") {
        node.value = String(val);
      } else if (k === "checked" || k === "disabled" || k === "selected") {
        node[k] = Boolean(val);
      } else if (k === "draggable") {
        node.draggable = Boolean(val);
        node.setAttribute("draggable", val ? "true" : "false");
      } else if (k.startsWith("on") && typeof val === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), val);
      } else {
        node.setAttribute(k, String(val));
      }
    });
  }
  if (children) {
    (Array.isArray(children) ? children : [children]).forEach((ch) => {
      if (ch === null || ch === undefined || ch === false) return;
      if (typeof ch === "string" || typeof ch === "number") {
        node.appendChild(document.createTextNode(String(ch)));
      } else {
        node.appendChild(ch);
      }
    });
  }
  return node;
}

function clearNode(node) {
  while (node && node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function slugifyId(text, prefix) {
  const slug = String(text || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return (prefix ? prefix + "_" : "") + (slug || "item");
}

function uniqueId(base, existingSet) {
  if (!existingSet.has(base)) return base;
  let i = 2;
  while (existingSet.has(base + "_" + i)) i += 1;
  return base + "_" + i;
}

function fmtHms(sec) {
  const total = Math.max(0, Math.round(Number(sec) || 0));
  const hh = Math.floor(total / 3600);
  const mm = Math.floor((total % 3600) / 60);
  const ss = total % 60;
  return (
    String(hh).padStart(2, "0") +
    ":" +
    String(mm).padStart(2, "0") +
    ":" +
    String(ss).padStart(2, "0")
  );
}

function fmtTPlus(sec) {
  return "T+" + fmtHms(sec);
}

function fmtDelay(sec) {
  return "+ " + fmtHms(sec);
}

function parseDurationInput(raw) {
  if (raw === null || raw === undefined) return null;
  const text = String(raw).trim().toLowerCase();
  if (!text) return null;
  if (text.indexOf(":") >= 0) {
    const parts = text.split(":").map((p) => Number(p));
    if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    return null;
  }
  const unitMatch = text.match(/^([0-9]*\.?[0-9]+)\s*(s|sec|m|min|h|hr)?$/);
  if (!unitMatch) return null;
  const val = parseFloat(unitMatch[1]);
  if (!Number.isFinite(val) || val < 0) return null;
  const unit = unitMatch[2] || "s";
  if (unit === "m" || unit === "min") return val * 60;
  if (unit === "h" || unit === "hr") return val * 3600;
  return val;
}

function inferMacroSubsystem(macro, compMap, macroMap, visited) {
  const seen = visited || new Set();
  if (!macro || seen.has(macro.id)) return "Custom";
  const nextSeen = new Set(seen);
  nextSeen.add(macro.id);
  const subsysSet = new Set();
  (macro.steps || []).forEach((step) => {
    if (step.kind === "macro" && step.subMacroId && macroMap[step.subMacroId]) {
      subsysSet.add(inferMacroSubsystem(macroMap[step.subMacroId], compMap, macroMap, nextSeen));
    } else if (step.kind === "command") {
      const comp = compMap[step.componentId];
      if (comp && comp.subsystem) subsysSet.add(comp.subsystem);
    }
  });
  subsysSet.delete("Custom");
  if (subsysSet.size === 0) return "Custom";
  if (subsysSet.size === 1) return Array.from(subsysSet)[0];
  return "Multi-Subsystem";
}

function getCompMap(ws) {
  const map = {};
  (ws.components || []).forEach((c) => {
    map[c.id] = c;
  });
  return map;
}

function getMacroMap(ws) {
  const map = {};
  (ws.macros || []).forEach((m) => {
    map[m.id] = m;
  });
  return map;
}

function getCmdById(comp, cmdId) {
  if (!comp) return null;
  const cmds = comp.commands || [];
  for (let i = 0; i < cmds.length; i += 1) {
    if (cmds[i].id === cmdId) return cmds[i];
  }
  return null;
}

function defaultArgsForCommand(cmd) {
  const args = {};
  ((cmd && cmd.parameters) || []).forEach((p) => {
    if (p.default !== undefined && p.default !== null) {
      args[p.name] = p.default;
    } else if (p.type === "boolean") {
      args[p.name] = false;
    } else if (p.type === "enum" && p.enumValues && p.enumValues.length) {
      args[p.name] = p.enumValues[0];
    } else if (p.type === "integer" || p.type === "float") {
      args[p.name] = p.min !== null && p.min !== undefined ? p.min : 0;
    } else {
      args[p.name] = "";
    }
  });
  return args;
}

function resolveCommandWatts(cmd, args) {
  if (!cmd || !cmd.powerEffect) return null;
  const pw = cmd.powerEffect;
  let w = Number(pw.baseWatts) || 0;
  if (pw.modeParam && args && args[pw.modeParam] !== undefined) {
    const mk = String(args[pw.modeParam]);
    if (pw.modeWattsMap && pw.modeWattsMap[mk] !== undefined) {
      w = Number(pw.modeWattsMap[mk]);
    }
  }
  if (pw.scaleParam && args && args[pw.scaleParam] !== undefined && args[pw.scaleParam] !== null) {
    const num = Number(args[pw.scaleParam]);
    if (Number.isFinite(num)) {
      w += (Number(pw.wattsPerUnit) || 0) * Math.abs(num);
    }
  }
  return Math.max(0, w);
}

function resolveCommandDuration(cmd, args) {
  if (!cmd) return null;
  const pw = cmd.powerEffect;
  const pt = cmd.pointingEffect;
  let best = null;
  [pw, pt].forEach((eff) => {
    if (!eff) return;
    let d = null;
    if (eff.durationParam && args && args[eff.durationParam] !== undefined && args[eff.durationParam] !== null) {
      const v = Number(args[eff.durationParam]);
      if (Number.isFinite(v) && v > 0) d = v;
    } else if (eff.durationSec !== undefined && eff.durationSec !== null && Number(eff.durationSec) > 0) {
      d = Number(eff.durationSec);
    }
    if (d !== null && (best === null || d > best)) best = d;
  });
  return best;
}

function computeMacroStepTimings(macro, macroMap, visited, memo) {
  if (!macro) return { entries: [], delaySum: 0, maxEnd: 0, hitCycle: false };
  const activeMemo = memo || {};
  if (activeMemo[macro.id]) return activeMemo[macro.id];
  const seen = visited || new Set();
  if (seen.has(macro.id)) return { entries: [], delaySum: 0, maxEnd: 0, hitCycle: true };
  const nextSeen = new Set(seen);
  nextSeen.add(macro.id);
  let cursor = 0;
  let maxEnd = 0;
  let hitCycle = false;
  const entries = [];
  (macro.steps || []).forEach((step) => {
    const delay = Math.max(0, Number(step.delaySec) || 0);
    cursor += delay;
    const startSec = cursor;
    let subSpan = 0;
    if (step.kind === "macro" && step.subMacroId && macroMap[step.subMacroId]) {
      const sub = computeMacroStepTimings(macroMap[step.subMacroId], macroMap, nextSeen, activeMemo);
      if (sub.hitCycle) hitCycle = true;
      subSpan = sub.delaySum;
      if (startSec + sub.maxEnd > maxEnd) maxEnd = startSec + sub.maxEnd;
      cursor += subSpan;
    }
    entries.push({ step, startSec, delaySec: delay, subSpan });
    if (cursor > maxEnd) maxEnd = cursor;
  });
  const result = { entries, delaySum: cursor, maxEnd, hitCycle };
  if (!hitCycle) activeMemo[macro.id] = result;
  return result;
}

function _computeMacroMetrics(macro, compMap, macroMap, visited, memo) {
  if (!macro) return { delaySum: 0, maxEnd: 0, hitCycle: false };
  const activeMemo = memo || {};
  if (activeMemo[macro.id]) return activeMemo[macro.id];
  const seen = visited || new Set();
  if (seen.has(macro.id)) return { delaySum: 0, maxEnd: 0, hitCycle: true };
  const nextSeen = new Set(seen);
  nextSeen.add(macro.id);
  let cursor = 0;
  let maxEnd = 0;
  let hitCycle = false;
  (macro.steps || []).forEach((step) => {
    cursor += Math.max(0, Number(step.delaySec) || 0);
    if (step.kind === "macro" && step.subMacroId && macroMap[step.subMacroId]) {
      const sub = _computeMacroMetrics(macroMap[step.subMacroId], compMap, macroMap, nextSeen, activeMemo);
      if (sub.hitCycle) hitCycle = true;
      if (cursor + sub.maxEnd > maxEnd) maxEnd = cursor + sub.maxEnd;
      cursor += sub.delaySum;
    } else if (step.kind === "command") {
      const comp = compMap[step.componentId];
      const cmd = getCmdById(comp, step.commandId);
      const args = Object.assign({}, defaultArgsForCommand(cmd), step.args || {});
      const dur = resolveCommandDuration(cmd, args) || 0;
      if (cursor + dur > maxEnd) maxEnd = cursor + dur;
    }
    if (cursor > maxEnd) maxEnd = cursor;
  });
  const result = { delaySum: cursor, maxEnd, hitCycle };
  if (!hitCycle) activeMemo[macro.id] = result;
  return result;
}

function computeMacroDurationSec(macro, compMap, macroMap, visited, memo) {
  if (!macro) return 0;
  return Math.max(_computeMacroMetrics(macro, compMap, macroMap, visited, memo).maxEnd, 30);
}

function wouldCreateCycle(macroMap, parentMacroId, candidateSubId) {
  if (!parentMacroId || !candidateSubId) return false;
  if (parentMacroId === candidateSubId) return true;
  const stack = [candidateSubId];
  const visited = new Set();
  while (stack.length > 0) {
    const cur = stack.pop();
    if (cur === parentMacroId) return true;
    if (visited.has(cur)) continue;
    visited.add(cur);
    const m = macroMap[cur];
    if (!m) continue;
    (m.steps || []).forEach((s) => {
      if (s.kind === "macro" && s.subMacroId) stack.push(s.subMacroId);
    });
  }
  return false;
}

function expandPlacementTimes(plc, orbitCtx) {
  const periodSec = Number((orbitCtx && orbitCtx.periodSec) || 5676);
  const numOrbits = Number((orbitCtx && orbitCtx.numOrbits) || 1);
  const totalSec = numOrbits * periodSec;
  const maxOrb = Math.max(1, Math.ceil(numOrbits - 1e-9));
  const startSec = Math.max(0, Number(plc.startSec) || 0);
  const out = [];
  if (plc.orbit === "absolute") {
    if (startSec <= totalSec) out.push({ t: startSec, ghost: false, orb: Math.floor(startSec / periodSec) + 1 });
    return out;
  }
  if (plc.orbit === "all") {
    for (let k = 1; k <= maxOrb; k += 1) {
      const t = (k - 1) * periodSec + startSec;
      if (t < totalSec) out.push({ t, ghost: k > 1, orb: k });
    }
    return out;
  }
  const list = Array.isArray(plc.orbit) ? plc.orbit : [Number(plc.orbit)];
  list.forEach((orbNum) => {
    if (Number.isInteger(orbNum) && orbNum >= 1 && orbNum <= maxOrb) {
      const t = (orbNum - 1) * periodSec + startSec;
      if (t < totalSec) out.push({ t, ghost: false, orb: orbNum });
    }
  });
  return out;
}

function validateWorkspace(ws, orbitCtx) {
  const issues = [];
  const compMap = getCompMap(ws);
  const macroMap = getMacroMap(ws);

  // Cycle detection via DFS
  const visit = {};
  const reported = new Set();
  function dfs(mid, stack) {
    visit[mid] = 1;
    const m = macroMap[mid];
    ((m && m.steps) || []).forEach((step) => {
      if (step.kind !== "macro" || !step.subMacroId || !macroMap[step.subMacroId]) return;
      const tid = step.subMacroId;
      if (visit[tid] === 1) {
        const edge = mid + "->" + tid;
        if (!reported.has(edge)) {
          reported.add(edge);
          const idx = stack.indexOf(tid);
          issues.push({
            severity: "error",
            code: "CIRCULAR_MACRO",
            message: "Circular macro reference: " + stack.slice(idx).concat(tid).join(" -> "),
            macroId: mid,
            stepId: step.stepId,
          });
        }
      } else if (!visit[tid]) {
        dfs(tid, stack.concat(tid));
      }
    });
    visit[mid] = 2;
  }
  Object.keys(macroMap).forEach((mid) => {
    if (!visit[mid]) dfs(mid, [mid]);
  });

  // Steps & parameter bounds
  (ws.macros || []).forEach((m) => {
    (m.steps || []).forEach((step) => {
      const delay = Number(step.delaySec);
      if (!Number.isFinite(delay) || delay < 0) {
        issues.push({
          severity: "error",
          code: "INVALID_DELAY",
          message: m.name + ": step delay must be finite and >= 0 s.",
          macroId: m.id,
          stepId: step.stepId,
        });
      }
      if (step.kind === "macro") {
        if (!step.subMacroId || !macroMap[step.subMacroId]) {
          issues.push({
            severity: "error",
            code: "MISSING_SUB_MACRO",
            message: m.name + ": references deleted sub-macro '" + (step.subMacroId || "") + "'.",
            macroId: m.id,
            stepId: step.stepId,
          });
        }
        return;
      }
      const comp = compMap[step.componentId];
      if (!comp) {
        issues.push({
          severity: "error",
          code: "MISSING_COMPONENT",
          message: m.name + ": references deleted component '" + (step.componentId || "") + "'.",
          macroId: m.id,
          stepId: step.stepId,
          componentId: step.componentId,
        });
        return;
      }
      const cmd = getCmdById(comp, step.commandId);
      if (!cmd) {
        issues.push({
          severity: "error",
          code: "MISSING_COMMAND",
          message: m.name + ": missing command '" + (step.commandId || "") + "' on " + comp.name + ".",
          macroId: m.id,
          stepId: step.stepId,
          componentId: comp.id,
        });
        return;
      }
      const stepArgs = step.args || {};
      (cmd.parameters || []).forEach((p) => {
        const val = stepArgs[p.name] !== undefined ? stepArgs[p.name] : p.default;
        if (val === undefined || val === null) {
          issues.push({
            severity: "error",
            code: "MISSING_ARG",
            message: m.name + "." + cmd.name + ": missing '" + p.name + "'.",
            macroId: m.id,
            stepId: step.stepId,
            componentId: comp.id,
          });
          return;
        }
        if (p.type === "float" || p.type === "integer") {
          const num = Number(val);
          if (typeof val === "boolean" || !Number.isFinite(num)) {
            issues.push({
              severity: "error",
              code: "INVALID_ARG_TYPE",
              message: p.name + " must be numeric.",
              macroId: m.id,
              stepId: step.stepId,
              componentId: comp.id,
            });
            return;
          }
          if (p.type === "integer" && !Number.isInteger(num)) {
            issues.push({
              severity: "error",
              code: "INVALID_ARG_TYPE",
              message: p.name + " must be an integer.",
              macroId: m.id,
              stepId: step.stepId,
              componentId: comp.id,
            });
          }
          if (p.min !== null && p.min !== undefined && num < p.min - 1e-9) {
            issues.push({
              severity: "error",
              code: "ARG_OUT_OF_RANGE",
              message: p.name + " (" + num + ") < min " + p.min + ".",
              macroId: m.id,
              stepId: step.stepId,
              componentId: comp.id,
            });
          }
          if (p.max !== null && p.max !== undefined && num > p.max + 1e-9) {
            issues.push({
              severity: "error",
              code: "ARG_OUT_OF_RANGE",
              message: p.name + " (" + num + ") > max " + p.max + ".",
              macroId: m.id,
              stepId: step.stepId,
              componentId: comp.id,
            });
          }
        } else if (p.type === "enum" && p.enumValues && p.enumValues.length) {
          if (p.enumValues.indexOf(String(val)) < 0) {
            issues.push({
              severity: "error",
              code: "INVALID_ENUM",
              message: p.name + "='" + val + "' not in allowed enum values.",
              macroId: m.id,
              stepId: step.stepId,
              componentId: comp.id,
            });
          }
        }
      });
    });
  });

  // Placement references & simultaneous target conflict warnings
  const seenTargets = {};
  const timingsMemo = {};
  const cmdEntriesByMacro = {};
  (ws.placements || []).forEach((plc) => {
    if (!plc.enabled) return;
    const m = macroMap[plc.macroId];
    if (!m) {
      issues.push({
        severity: "error",
        code: "MISSING_MACRO",
        message: "Timeline placement references missing macro '" + plc.macroId + "'.",
        placementId: plc.placementId,
      });
      return;
    }
    if (!cmdEntriesByMacro[m.id]) {
      const timings = computeMacroStepTimings(m, macroMap, undefined, timingsMemo);
      const resolved = [];
      timings.entries.forEach((entry) => {
        if (entry.step.kind !== "command") return;
        const comp = compMap[entry.step.componentId];
        const cmd = getCmdById(comp, entry.step.commandId);
        if (!comp || !cmd) return;
        const targets = [];
        if (cmd.powerEffect) targets.push("c:" + comp.id);
        if (cmd.pointingEffect) targets.push("adcs");
        if (targets.length === 0) return;
        resolved.push({
          startSec: entry.startSec,
          stepId: entry.step.stepId,
          compName: comp.name,
          targets,
        });
      });
      cmdEntriesByMacro[m.id] = resolved;
    }
    const cmdEntries = cmdEntriesByMacro[m.id];
    const fires = expandPlacementTimes(plc, orbitCtx);
    fires.forEach((f) => {
      cmdEntries.forEach((ce) => {
        const tb = Math.round((f.t + ce.startSec) * 1000);
        ce.targets.forEach((tk) => {
          const key = tk + "@" + tb;
          const prev = seenTargets[key];
          if (prev && prev.placementId !== plc.placementId) {
            issues.push({
              severity: "warning",
              code: "SIMULTANEOUS_TARGET_CONFLICT",
              message:
                "Conflict on " +
                (tk === "adcs" ? "ADCS pointing" : ce.compName) +
                " at t=" +
                ((f.t + ce.startSec) / 60).toFixed(2) +
                "m (" +
                prev.label +
                " vs " +
                (plc.label || m.name) +
                ").",
              placementId: plc.placementId,
              macroId: m.id,
              stepId: ce.stepId,
            });
          }
          seenTargets[key] = { placementId: plc.placementId, label: plc.label || m.name };
        });
      });
    });
  });

  return issues;
}

function safeReadDraft(key) {
  try {
    if (typeof localStorage === "undefined") return null;
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch (_err) {
    return null;
  }
}

function safeWriteDraft(key, ws) {
  try {
    if (typeof localStorage === "undefined") return;
    localStorage.setItem(key, JSON.stringify(ws));
  } catch (_err) {
    // Ignore storage quota or sandbox restrictions.
  }
}

function safeClearDraft(key) {
  try {
    if (typeof localStorage === "undefined") return;
    localStorage.removeItem(key);
  } catch (_err) {
    // Ignore storage errors.
  }
}
