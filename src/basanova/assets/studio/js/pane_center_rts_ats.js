/* Center pane: RTS Vertical Block Sequencer, '/' command palette, Mini Strip, and ATS Swimlane Timeline. */

function getSlashCandidates(ws, activeMacroId, query) {
  const q = String(query || "").replace(/^\//, "").trim().toLowerCase();
  const macroMap = getMacroMap(ws);
  const items = [];
  (ws.components || []).forEach((comp) => {
    (comp.commands || []).forEach((cmd) => {
      const label = comp.subsystem + " > " + comp.name + " > " + cmd.name;
      if (!q || label.toLowerCase().indexOf(q) >= 0) {
        items.push({ kind: "command", componentId: comp.id, commandId: cmd.id, label, hint: "A" + comp.apid });
      }
    });
  });
  (ws.macros || []).forEach((m) => {
    if (wouldCreateCycle(macroMap, activeMacroId, m.id)) return;
    const label = "Macro > " + m.name;
    if (!q || label.toLowerCase().indexOf(q) >= 0) {
      items.push({ kind: "macro", macroId: m.id, label, hint: (m.steps || []).length + " steps" });
    }
  });
  return items.slice(0, 14);
}

function renderRtsPane(ctrl, issues) {
  const container = ctrl.dom.centerRts;
  clearNode(container);
  const ws = ctrl.state.workspace;
  const compMap = getCompMap(ws);
  const macroMap = getMacroMap(ws);
  const activeMacro = macroMap[ws.activeMacroId] || (ws.macros && ws.macros[0]) || null;
  if (activeMacro && ws.activeMacroId !== activeMacro.id) {
    ws.activeMacroId = activeMacro.id;
  }

  // Header bar
  const header = makeEl("div", { className: "macro-header" });
  const row1 = makeEl("div", { className: "macro-header-row" }, [
    makeEl(
      "select",
      {
        className: "studio-select",
        "aria-label": "Active macro",
        onChange: (ev) => {
          ws.activeMacroId = ev.target.value;
          ctrl.state.selection = null;
          ctrl.render();
        },
      },
      (ws.macros || []).map((m) =>
        makeEl("option", { value: m.id, text: m.name, selected: activeMacro && m.id === activeMacro.id })
      )
    ),
    makeEl("button", { type: "button", className: "btn-sm btn-accent", text: "+ New Macro", onClick: () => ctrl.createMacro() }),
    makeEl("button", {
      type: "button",
      className: "btn-sm btn-ghost",
      text: "Duplicate",
      disabled: !activeMacro,
      onClick: () => activeMacro && ctrl.duplicateMacro(activeMacro.id),
    }),
    makeEl("button", {
      type: "button",
      className: "btn-sm btn-danger",
      text: "Delete",
      disabled: !activeMacro,
      onClick: () => activeMacro && ctrl.deleteMacro(activeMacro.id),
    }),
    makeEl("button", {
      type: "button",
      className: "btn-sm btn-ghost",
      text: "Schedule on Timeline",
      disabled: !activeMacro,
      onClick: () => activeMacro && ctrl.addMacroPlacement(activeMacro.id, 0, "all"),
    }),
  ]);
  header.appendChild(row1);

  if (activeMacro) {
    header.appendChild(
      makeEl("div", { className: "macro-header-row" }, [
        makeEl("input", {
          type: "text",
          className: "studio-input",
          placeholder: "Macro name",
          value: activeMacro.name,
          onInput: (ev) => {
            activeMacro.name = ev.target.value;
            ctrl.markDirty();
          },
          onChange: () => {
            ctrl.render();
          },
        }),
        makeEl("input", {
          type: "text",
          className: "studio-input",
          placeholder: "Trigger condition notes...",
          value: activeMacro.triggerNotes || "",
          onInput: (ev) => {
            activeMacro.triggerNotes = ev.target.value;
            ctrl.markDirty();
          },
        }),
        makeEl("span", { className: "apid-chip", text: "ID: " + activeMacro.id }),
      ])
    );
  }
  container.appendChild(header);

  const body = makeEl("div", { className: "rts-body" });
  if (!activeMacro) {
    body.appendChild(makeEl("div", { className: "empty-hint", text: "Create a macro to begin sequencing." }));
    container.appendChild(body);
    return;
  }

  const issueByStep = {};
  issues.forEach((it) => {
    if (it.macroId === activeMacro.id && it.stepId) {
      if (!issueByStep[it.stepId] || it.severity === "error") issueByStep[it.stepId] = it;
    }
  });

  const makeDropzone = (insertIdx) => {
    const dz = makeEl("div", {
      className: "rts-dropzone",
      onDragOver: (ev) => {
        ev.preventDefault();
        dz.classList.add("over");
      },
      onDragLeave: () => dz.classList.remove("over"),
      onDrop: (ev) => {
        ev.preventDefault();
        dz.classList.remove("over");
        ctrl.handleRtsDrop(insertIdx);
      },
    });
    return dz;
  };

  const timings = computeMacroStepTimings(activeMacro, macroMap);
  timings.entries.forEach((entry, idx) => {
    const step = entry.step;
    body.appendChild(makeDropzone(idx));

    // Relative Δt delay connector badge
    const isEditingDelay = ctrl.state.editingDelayStepId === step.stepId;
    const connector = makeEl("div", { className: "delay-connector" }, [
      makeEl("div", { className: "delay-gutter", text: "Δt" }),
    ]);
    if (isEditingDelay) {
      const inp = makeEl("input", {
        type: "text",
        className: "studio-input",
        placeholder: "e.g. 15, 2m, 00:02:00",
        value: fmtHms(step.delaySec || 0),
        onKeyDown: (ev) => {
          if (ev.key === "Enter") {
            const parsed = parseDurationInput(inp.value);
            if (parsed !== null) step.delaySec = parsed;
            ctrl.state.editingDelayStepId = null;
            ctrl.markDirty({ deferStatus: true });
            ctrl.render();
          } else if (ev.key === "Escape") {
            ctrl.state.editingDelayStepId = null;
            ctrl.render();
          }
        },
        onBlur: () => {
          const parsed = parseDurationInput(inp.value);
          if (parsed !== null) step.delaySec = parsed;
          ctrl.state.editingDelayStepId = null;
          ctrl.markDirty({ deferStatus: true });
          ctrl.render();
        },
      });
      connector.appendChild(makeEl("div", { className: "delay-inline-edit" }, [inp]));
      if (typeof inp.focus === "function") {
        setTimeout(() => {
          inp.focus();
          if (typeof inp.select === "function") inp.select();
        }, 0);
      }
    } else {
      connector.appendChild(
        makeEl("button", {
          type: "button",
          className: "delay-badge",
          title: "Click to edit relative wait time (seconds)",
          text: fmtDelay(step.delaySec || 0),
          onClick: () => {
            ctrl.state.editingDelayStepId = step.stepId;
            ctrl.render();
          },
        })
      );
    }
    body.appendChild(connector);

    // Cumulative T+ gutter + step card
    const stepIssue = issueByStep[step.stepId];
    const isSel =
      ctrl.state.selection &&
      ctrl.state.selection.kind === "step" &&
      ctrl.state.selection.macroId === activeMacro.id &&
      ctrl.state.selection.stepId === step.stepId;

    let cardTitle = "";
    const metaChips = [];
    let nestedPreviewEl = null;

    if (step.kind === "macro") {
      const sub = macroMap[step.subMacroId];
      cardTitle = "CALL " + (sub ? sub.name : "[Missing: " + step.subMacroId + "]");
      metaChips.push(makeEl("span", { className: "subsys-badge CDH", text: "NESTED MACRO" }));
      if (sub) {
        const expanded = Boolean(ctrl.state.expandedNested[step.stepId]);
        metaChips.push(
          makeEl("button", {
            type: "button",
            className: "btn-sm btn-ghost",
            text: expanded ? "Hide preview" : "Preview (" + (sub.steps || []).length + ")",
            onClick: (ev) => {
              ev.stopPropagation();
              ctrl.state.expandedNested[step.stepId] = !expanded;
              ctrl.render();
            },
          })
        );
        if (expanded) {
          const subTimings = computeMacroStepTimings(sub, macroMap);
          nestedPreviewEl = makeEl(
            "div",
            { className: "nested-preview" },
            subTimings.entries.length
              ? subTimings.entries.map((se) => {
                  const sc = compMap[se.step.componentId];
                  const sd = getCmdById(sc, se.step.commandId);
                  const txt =
                    se.step.kind === "macro"
                      ? "CALL " + ((macroMap[se.step.subMacroId] || {}).name || se.step.subMacroId)
                      : (sc ? sc.name : "?") + "." + (sd ? sd.name : "?");
                  return makeEl("div", { text: fmtTPlus(entry.startSec + se.startSec) + "  " + txt });
                })
              : [makeEl("div", { text: "(empty sub-macro)" })]
          );
        }
      }
    } else {
      const comp = compMap[step.componentId];
      const cmd = getCmdById(comp, step.commandId);
      const args = Object.assign({}, defaultArgsForCommand(cmd), step.args || {});
      const argSummary = Object.keys(args)
        .map((k) => k + "=" + args[k])
        .join(", ");
      cardTitle = (comp ? comp.name : "[Deleted: " + step.componentId + "]") + "." + (cmd ? cmd.name : "[Missing]") + "(" + argSummary + ")";
      if (comp) metaChips.push(makeEl("span", { className: "subsys-badge " + comp.subsystem, text: comp.subsystem }));
      const watts = resolveCommandWatts(cmd, args);
      if (watts !== null) metaChips.push(makeEl("span", { className: "apid-chip", text: watts.toFixed(1) + " W" }));
      const dur = resolveCommandDuration(cmd, args);
      metaChips.push(makeEl("span", { className: "apid-chip", text: dur ? dur + "s" : "latched" }));
      if (cmd && cmd.pointingEffect) {
        metaChips.push(makeEl("span", { className: "apid-chip", text: "ADCS: " + cmd.pointingEffect.pointing }));
      }
    }

    if (stepIssue) {
      metaChips.push(
        makeEl("span", {
          className: "val-chip" + (stepIssue.severity === "warning" ? " warn" : ""),
          text: stepIssue.message,
        })
      );
    }

    const card = makeEl(
      "div",
      {
        className:
          "step-card" +
          (isSel ? " selected" : "") +
          (stepIssue && stepIssue.severity === "error" ? " has-error" : "") +
          (stepIssue && stepIssue.severity === "warning" ? " has-warn" : ""),
        draggable: true,
        onClick: () => {
          ctrl.state.selection = { kind: "step", macroId: activeMacro.id, stepId: step.stepId };
          ctrl.state.rightTab = "inspector";
          ctrl.render();
        },
        onDragStart: (ev) => {
          ctrl.state.dragPayload = { kind: "reorder", macroId: activeMacro.id, fromIndex: idx };
          if (ev.dataTransfer) {
            ev.dataTransfer.setData("text/plain", JSON.stringify(ctrl.state.dragPayload));
            ev.dataTransfer.effectAllowed = "move";
          }
        },
        onDragEnd: () => {
          ctrl.state.dragPayload = null;
        },
      },
      [
        makeEl("div", { className: "step-top" }, [
          makeEl("span", { className: "step-title", text: cardTitle }),
          makeEl("div", { style: "display:flex;gap:3px;" }, [
            makeEl("button", {
              type: "button",
              className: "btn-sm btn-ghost",
              title: "Move step up",
              text: "↑",
              disabled: idx === 0,
              onClick: (ev) => {
                ev.stopPropagation();
                ctrl.moveStep(activeMacro.id, idx, idx - 1);
              },
            }),
            makeEl("button", {
              type: "button",
              className: "btn-sm btn-ghost",
              title: "Move step down",
              text: "↓",
              disabled: idx === activeMacro.steps.length - 1,
              onClick: (ev) => {
                ev.stopPropagation();
                ctrl.moveStep(activeMacro.id, idx, idx + 1);
              },
            }),
            makeEl("button", {
              type: "button",
              className: "btn-sm btn-danger",
              title: "Delete step",
              text: "×",
              onClick: (ev) => {
                ev.stopPropagation();
                ctrl.deleteStep(activeMacro.id, step.stepId);
              },
            }),
          ]),
        ]),
        makeEl("div", { className: "step-meta" }, metaChips),
        nestedPreviewEl,
      ]
    );

    body.appendChild(
      makeEl("div", { className: "step-row" }, [
        makeEl("div", { className: "tplus-gutter", text: fmtTPlus(entry.startSec) }),
        card,
      ])
    );
  });

  body.appendChild(makeDropzone(activeMacro.steps.length));

  // Quick-search '/' command palette bar
  const slashWrap = makeEl("div", { className: "slash-bar" });
  const slashPopover = makeEl("div", { className: "slash-popover hidden" });
  const slashInput = makeEl("input", {
    type: "text",
    className: "studio-input",
    "data-role": "slash-input",
    placeholder: "Press / to quick-insert command or macro (e.g. /cam, /sun)...",
    value: ctrl.state.slashQuery || "",
    onInput: (ev) => {
      ctrl.state.slashQuery = ev.target.value;
      ctrl.state.slashIndex = 0;
      ctrl.state.slashOpen = true;
      ctrl.renderSlashPopover(slashPopover, activeMacro.id);
    },
    onFocus: () => {
      ctrl.state.slashOpen = true;
      ctrl.renderSlashPopover(slashPopover, activeMacro.id);
    },
    onKeyDown: (ev) => {
      const cands = getSlashCandidates(ctrl.state.workspace, activeMacro.id, ctrl.state.slashQuery || "");
      if (ev.key === "Escape") {
        ctrl.state.slashOpen = false;
        ctrl.renderSlashPopover(slashPopover, activeMacro.id);
      } else if (ev.key === "ArrowDown" && cands.length > 0) {
        ev.preventDefault();
        ctrl.state.slashOpen = true;
        ctrl.state.slashIndex = ((ctrl.state.slashIndex || 0) + 1) % cands.length;
        ctrl.renderSlashPopover(slashPopover, activeMacro.id);
      } else if (ev.key === "ArrowUp" && cands.length > 0) {
        ev.preventDefault();
        ctrl.state.slashOpen = true;
        ctrl.state.slashIndex = ((ctrl.state.slashIndex || 0) - 1 + cands.length) % cands.length;
        ctrl.renderSlashPopover(slashPopover, activeMacro.id);
      } else if (ev.key === "Enter" && cands.length > 0) {
        ev.preventDefault();
        const idx = Math.max(0, Math.min(cands.length - 1, ctrl.state.slashIndex || 0));
        const chosen = cands[idx];
        if (chosen.kind === "command") {
          ctrl.insertCommandStep(chosen.componentId, chosen.commandId);
        } else {
          ctrl.insertMacroStep(chosen.macroId);
        }
        ctrl.state.slashQuery = "";
        ctrl.state.slashIndex = 0;
        ctrl.state.slashOpen = false;
        ctrl.render();
      }
    },
  });
  ctrl.dom.slashInput = slashInput;
  slashWrap.appendChild(
    makeEl("div", { className: "slash-row" }, [
      makeEl("button", {
        type: "button",
        className: "btn-sm btn-accent",
        text: "+ Add Step",
        onClick: () => {
          ctrl.state.slashOpen = !ctrl.state.slashOpen;
          ctrl.renderSlashPopover(slashPopover, activeMacro.id);
        },
      }),
      slashInput,
    ])
  );
  slashWrap.appendChild(slashPopover);
  body.appendChild(slashWrap);
  if (ctrl.state.slashOpen) {
    ctrl.renderSlashPopover(slashPopover, activeMacro.id);
  }

  container.appendChild(body);
}

function renderMiniStrip(ctrl) {
  const strip = ctrl.dom.miniStrip;
  clearNode(strip);
  const ctx = ctrl.state.orbitContext || { periodSec: 5676, numOrbits: 1, totalSec: 5676, eclipseBands: [] };
  const totalSec = Math.max(1, Number(ctx.totalSec) || Number(ctx.periodSec) * Number(ctx.numOrbits));
  const open = Boolean(ctrl.state.miniStripOpen);

  strip.appendChild(
    makeEl("div", { className: "mini-strip-head" }, [
      makeEl("span", {
        text:
          "Orbit Strip (" +
          (ctx.numOrbits || 1) +
          " orb · " +
          (ctrl.state.workspace.placements || []).length +
          " scheduled blocks)",
      }),
      makeEl("button", {
        type: "button",
        className: "btn-sm btn-ghost",
        text: open ? "Hide" : "Show",
        onClick: () => {
          ctrl.state.miniStripOpen = !open;
          renderMiniStrip(ctrl);
        },
      }),
    ])
  );
  if (!open) return;

  const track = makeEl("div", { className: "mini-track" });
  (ctx.eclipseBands || []).forEach((b) => {
    const left = Math.max(0, Math.min(100, (b[0] / totalSec) * 100));
    const width = Math.max(0, Math.min(100 - left, ((b[1] - b[0]) / totalSec) * 100));
    track.appendChild(makeEl("div", { className: "mini-eclipse", style: "left:" + left + "%;width:" + width + "%;" }));
  });
  const compMap = getCompMap(ctrl.state.workspace);
  const macroMap = getMacroMap(ctrl.state.workspace);
  (ctrl.state.workspace.placements || []).forEach((plc) => {
    if (!plc.enabled) return;
    const m = macroMap[plc.macroId];
    if (!m) return;
    const dur = computeMacroDurationSec(m, compMap, macroMap);
    expandPlacementTimes(plc, ctx).forEach((f) => {
      const left = Math.max(0, Math.min(100, (f.t / totalSec) * 100));
      const width = Math.max(1.2, Math.min(100 - left, (dur / totalSec) * 100));
      track.appendChild(
        makeEl("div", {
          className: "mini-block",
          title: (plc.label || m.name) + " @ " + (f.t / 60).toFixed(1) + "m",
          style: "left:" + left + "%;width:" + width + "%;" + (f.ghost ? "opacity:0.45;" : ""),
          onClick: () => {
            ctrl.state.centerView = "ats";
            ctrl.state.selection = { kind: "placement", placementId: plc.placementId };
            ctrl.state.rightTab = "inspector";
            ctrl.render();
          },
        })
      );
    });
  });
  strip.appendChild(track);
}

function renderAtsPane(ctrl, issues) {
  const container = ctrl.dom.centerAts;
  clearNode(container);
  const ws = ctrl.state.workspace;
  const ctx = ctrl.state.orbitContext || { periodSec: 5676, numOrbits: 1, totalSec: 5676, eclipseBands: [] };
  const totalSec = Math.max(60, Number(ctx.totalSec) || Number(ctx.periodSec) * Number(ctx.numOrbits));
  const compMap = getCompMap(ws);
  const macroMap = getMacroMap(ws);
  const conflictPlacements = new Set(
    (issues || [])
      .filter((it) => it.code === "SIMULTANEOUS_TARGET_CONFLICT" && it.placementId)
      .map((it) => it.placementId)
  );

  const toolbar = makeEl("div", { className: "ats-toolbar" }, [
    makeEl("label", { style: "font-size:11px;font-weight:600;", text: "Epoch UTC:" }),
    makeEl("input", {
      type: "text",
      className: "studio-input",
      value: ws.epochUtc || "2026-01-01T00:00:00Z",
      onInput: (ev) => {
        ws.epochUtc = ev.target.value;
        ctrl.markDirty();
      },
    }),
    makeEl(
      "button",
      {
        type: "button",
        className: "btn-sm btn-accent",
        text: "+ Place Active Macro",
        onClick: () => {
          if (ws.activeMacroId) ctrl.addMacroPlacement(ws.activeMacroId, 0, "all");
        },
      }
    ),
    makeEl("span", {
      className: "apid-chip",
      text: "Sunlit (amber) / Eclipse (slate) · Drag macros from left pane onto any lane",
    }),
  ]);
  container.appendChild(toolbar);

  const scroll = makeEl("div", { className: "ats-scroll" });
  const ruler = makeEl("div", { className: "ats-ruler" });
  const tickCount = 6;
  for (let i = 0; i <= tickCount; i += 1) {
    const tSec = (totalSec * i) / tickCount;
    const pct = (i / tickCount) * 100;
    const orbNum = (tSec / Math.max(1, ctx.periodSec)) + 1;
    const utcShort = formatUtcOffset(ws.epochUtc, tSec).slice(11, 16);
    ruler.appendChild(
      makeEl(
        "div",
        { className: "ats-tick", style: "left:" + pct + "%;" },
        [
          makeEl("div", { text: utcShort + "Z" }),
          makeEl("div", { style: "opacity:0.65;", text: "O" + orbNum.toFixed(1) + " T+" + (tSec / 60).toFixed(0) + "m" }),
        ]
      )
    );
  }
  scroll.appendChild(ruler);

  // Group macros & placements into primary subsystem swimlanes
  const laneOrder = ["ADCS", "CDH", "Power", "Payload", "Comms", "Thermal", "Multi-Subsystem", "Custom"];
  const lanesMap = {};
  (ws.macros || []).forEach((m) => {
    const subsys = inferMacroSubsystem(m, compMap, macroMap);
    if (!lanesMap[subsys]) lanesMap[subsys] = [];
    lanesMap[subsys].push(m);
  });
  const presentLanes = laneOrder.filter((name) => Boolean(lanesMap[name]));
  if (presentLanes.length === 0) presentLanes.push("Custom");

  presentLanes.forEach((laneName) => {
    const laneMacros = lanesMap[laneName] || [];
    const laneMacroIds = new Set(laneMacros.map((m) => m.id));
    const lanePlacements = (ws.placements || []).filter((p) => laneMacroIds.has(p.macroId));
    const track = makeEl("div", {
      className: "ats-lane-track",
      onDragOver: (ev) => ev.preventDefault(),
      onDrop: (ev) => {
        ev.preventDefault();
        const rect = track.getBoundingClientRect();
        const rel = rect.width > 0 ? Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width)) : 0;
        const dropSec = Math.round(rel * totalSec);
        const payload = ctrl.state.dragPayload;
        if (payload && payload.kind === "macro") {
          ctrl.addMacroPlacement(payload.macroId, dropSec, "absolute");
        } else if (payload && payload.kind === "move_placement") {
          const plc = (ws.placements || []).find((p) => p.placementId === payload.placementId);
          if (plc) {
            plc.orbit = "absolute";
            plc.startSec = dropSec;
            ctrl.markDirty({ deferStatus: true });
            ctrl.render();
          }
        }
        ctrl.state.dragPayload = null;
      },
    });
    (ctx.eclipseBands || []).forEach((b) => {
      const left = Math.max(0, Math.min(100, (b[0] / totalSec) * 100));
      const width = Math.max(0, Math.min(100 - left, ((b[1] - b[0]) / totalSec) * 100));
      track.appendChild(makeEl("div", { className: "mini-eclipse", style: "left:" + left + "%;width:" + width + "%;" }));
    });
    lanePlacements.forEach((plc) => {
      const macro = macroMap[plc.macroId];
      if (!macro) return;
      const dur = computeMacroDurationSec(macro, compMap, macroMap);
      const isSel =
        ctrl.state.selection &&
        ctrl.state.selection.kind === "placement" &&
        ctrl.state.selection.placementId === plc.placementId;
      const hasConflict = conflictPlacements.has(plc.placementId);
      expandPlacementTimes(plc, ctx).forEach((f) => {
        const left = Math.max(0, Math.min(100, (f.t / totalSec) * 100));
        const width = Math.max(2, Math.min(100 - left, (dur / totalSec) * 100));
        track.appendChild(
          makeEl("div", {
            className:
              "ats-block" +
              (f.ghost ? " ghost" : "") +
              (isSel ? " selected" : "") +
              (!plc.enabled ? " disabled" : "") +
              (hasConflict ? " conflict" : ""),
            draggable: !f.ghost,
            title:
              (plc.label || macro.name) +
              " @ T+" +
              (f.t / 60).toFixed(1) +
              " min" +
              (hasConflict ? " (conflict)" : ""),
            style: "left:" + left + "%;width:" + width + "%;",
            text: (hasConflict ? "⚠ " : "") + (plc.label || macro.name),
            onClick: () => {
              ctrl.state.selection = { kind: "placement", placementId: plc.placementId };
              ctrl.state.rightTab = "inspector";
              ctrl.render();
            },
            onDragStart: () => {
              ctrl.state.dragPayload = { kind: "move_placement", placementId: plc.placementId };
            },
          })
        );
      });
    });

    scroll.appendChild(
      makeEl("div", { className: "ats-lane" }, [
        makeEl("div", { className: "ats-lane-label" }, [
          makeEl("span", { className: "subsys-badge " + laneName, text: laneName }),
          makeEl("span", { style: "opacity:0.6;font-weight:400;margin-top:2px;", text: lanePlacements.length + " block(s)" }),
        ]),
        track,
      ])
    );
  });

  container.appendChild(scroll);
}
