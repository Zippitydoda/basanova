/* Right pane: context-sensitive typed Inspector and Live Output (JSON / .seq / YAML). */

function formatStepEffectText(cmd, stepArgs) {
  const mergedArgs = Object.assign({}, defaultArgsForCommand(cmd), stepArgs || {});
  const watts = resolveCommandWatts(cmd, mergedArgs);
  const dur = resolveCommandDuration(cmd, mergedArgs);
  return "Effect: " + (watts !== null ? watts.toFixed(1) + " W" : "no power override") + " · " + (dur ? dur + "s bounded" : "latched");
}

function renderRightPane(ctrl, issues) {
  const insp = ctrl.dom.inspectorBody;
  const out = ctrl.dom.outputBody;
  const showOutput = ctrl.state.rightTab === "output";
  insp.classList.toggle("hidden", showOutput);
  out.classList.toggle("hidden", !showOutput);

  if (showOutput) {
    renderLiveOutputTab(ctrl, out);
  } else {
    renderInspectorTab(ctrl, insp, issues);
  }
}

function renderInspectorTab(ctrl, container, issues) {
  clearNode(container);
  const ws = ctrl.state.workspace;
  const compMap = getCompMap(ws);
  const macroMap = getMacroMap(ws);
  const sel = ctrl.state.selection;

  if (!sel) {
    container.appendChild(
      makeEl("div", {
        className: "empty-hint",
        text: "Select a component, sequence step, or timeline placement to inspect and edit parameters.",
      })
    );
    return;
  }

  if (sel.kind === "component") {
    const comp = compMap[sel.componentId];
    if (!comp) {
      container.appendChild(makeEl("div", { className: "empty-hint", text: "Component not found." }));
      return;
    }
    container.appendChild(
      makeEl("div", { className: "preview-card" }, [
        makeEl("div", { style: "display:flex;justify-content:space-between;align-items:center;" }, [
          makeEl("strong", { text: comp.name }),
          makeEl("span", { className: "subsys-badge " + comp.subsystem, text: comp.subsystem }),
        ]),
        makeEl("div", { style: "opacity:0.75;margin-top:4px;", text: "APID: " + comp.apid + " · Idle: " + comp.idleWatts + " W" }),
        comp.eclipseWatts !== null && comp.eclipseWatts !== undefined
          ? makeEl("div", { style: "opacity:0.75;", text: "Eclipse auto-power: " + comp.eclipseWatts + " W" })
          : null,
        comp.description ? makeEl("p", { style: "margin:6px 0 0;font-size:11px;", text: comp.description }) : null,
      ])
    );
    container.appendChild(
      makeEl("button", {
        type: "button",
        className: "btn-primary",
        style: "width:100%;",
        text: "Edit Component & Commands",
        onClick: () => ctrl.openComponentDrawer(comp.id),
      })
    );
    return;
  }

  if (sel.kind === "placement") {
    const plc = (ws.placements || []).find((p) => p.placementId === sel.placementId);
    if (!plc) {
      container.appendChild(makeEl("div", { className: "empty-hint", text: "Placement not found." }));
      return;
    }
    const macro = macroMap[plc.macroId];
    container.appendChild(makeEl("div", { className: "preview-card" }, [makeEl("strong", { text: "ATS Placement: " + (macro ? macro.name : plc.macroId) })]));
    container.appendChild(
      makeEl("div", { className: "field-group" }, [
        makeEl("label", { className: "field-label", text: "Block Label" }),
        makeEl("input", {
          type: "text",
          className: "studio-input",
          value: plc.label || "",
          onInput: (ev) => {
            plc.label = ev.target.value;
            ctrl.markDirty();
          },
        }),
      ])
    );
    const scopeMode =
      plc.orbit === "all" ? "all" : plc.orbit === "absolute" ? "absolute" : "orbits";
    const orbitListStr = Array.isArray(plc.orbit)
      ? plc.orbit.join(", ")
      : scopeMode === "orbits"
      ? String(plc.orbit)
      : "1";
    container.appendChild(
      makeEl("div", { className: "field-group" }, [
        makeEl("label", { className: "field-label", text: "Orbit Scope" }),
        makeEl(
          "select",
          {
            className: "studio-select",
            onChange: (ev) => {
              const v = ev.target.value;
              plc.orbit = v === "all" || v === "absolute" ? v : [1];
              ctrl.markDirty({ deferStatus: true });
              ctrl.render();
            },
          },
          [
            makeEl("option", { value: "all", text: "Repeat every orbit (all)", selected: scopeMode === "all" }),
            makeEl("option", { value: "orbits", text: "Specific orbit(s)", selected: scopeMode === "orbits" }),
            makeEl("option", { value: "absolute", text: "Single absolute UTC time", selected: scopeMode === "absolute" }),
          ]
        ),
      ])
    );
    if (scopeMode === "orbits") {
      container.appendChild(
        makeEl("div", { className: "field-group" }, [
          makeEl("label", { className: "field-label", text: "Orbit Numbers (e.g. 1 or 1, 3)" }),
          makeEl("input", {
            type: "text",
            className: "studio-input",
            value: orbitListStr,
            onInput: (ev) => {
              const nums = ev.target.value
                .split(",")
                .map((x) => parseInt(x.trim(), 10))
                .filter((n) => Number.isInteger(n) && n >= 1);
              if (nums.length === 1) plc.orbit = nums[0];
              else if (nums.length > 1) plc.orbit = nums;
              ctrl.markDirty();
            },
            onChange: () => ctrl.render(),
          }),
        ])
      );
    }
    container.appendChild(
      makeEl("div", { className: "preview-card", style: "font-family:var(--st-code-font,monospace);font-size:11px;" }, [
        makeEl("div", { text: "UTC Exec: " + formatUtcOffset(ws.epochUtc, plc.startSec || 0) }),
      ])
    );
    container.appendChild(
      makeEl("div", { className: "field-group" }, [
        makeEl("label", { className: "field-label", text: "Start Offset (minutes)" }),
        makeEl("input", {
          type: "number",
          className: "studio-input",
          min: 0,
          step: 0.5,
          value: (Number(plc.startSec || 0) / 60).toFixed(2),
          onInput: (ev) => {
            plc.startSec = Math.max(0, (parseFloat(ev.target.value) || 0) * 60);
            ctrl.markDirty();
          },
        }),
      ])
    );
    container.appendChild(
      makeEl("div", { className: "field-group", style: "display:flex;align-items:center;gap:6px;" }, [
        makeEl("input", {
          type: "checkbox",
          checked: Boolean(plc.enabled),
          onChange: (ev) => {
            plc.enabled = Boolean(ev.target.checked);
            ctrl.markDirty({ deferStatus: true });
            ctrl.render();
          },
        }),
        makeEl("span", { text: "Enabled in simulation" }),
      ])
    );
    container.appendChild(
      makeEl("button", {
        type: "button",
        className: "btn-danger",
        style: "width:100%;",
        text: "Remove Placement",
        onClick: () => ctrl.deletePlacement(plc.placementId),
      })
    );
    return;
  }

  // Selected step editor
  const macro = macroMap[sel.macroId];
  const step = macro && (macro.steps || []).find((s) => s.stepId === sel.stepId);
  if (!macro || !step) {
    container.appendChild(makeEl("div", { className: "empty-hint", text: "Step not found." }));
    return;
  }

  const delayGroup = makeEl("div", { className: "field-group" }, [
    makeEl("label", { className: "field-label", text: "Relative Delay Δt (sec)" }),
    makeEl("input", {
      type: "number",
      className: "studio-input",
      min: 0,
      step: 1,
      value: step.delaySec || 0,
      onInput: (ev) => {
        step.delaySec = Math.max(0, parseFloat(ev.target.value) || 0);
        ctrl.markDirty({ deferStatus: true });
        ctrl.render();
      },
    }),
  ]);

  if (step.kind === "macro") {
    const sub = macroMap[step.subMacroId];
    container.appendChild(
      makeEl("div", { className: "preview-card" }, [
        makeEl("strong", { text: "Nested Macro: " + (sub ? sub.name : step.subMacroId) }),
        makeEl("div", { style: "opacity:0.75;margin-top:3px;", text: "Live reference — edits propagate automatically." }),
      ])
    );
    container.appendChild(delayGroup);
    return;
  }

  const comp = compMap[step.componentId];
  const cmd = getCmdById(comp, step.commandId);
  if (!comp || !cmd) {
    container.appendChild(
      makeEl("div", { className: "preview-card" }, [
        makeEl("strong", { style: "color:#dc2626;", text: "Broken Step Reference" }),
        makeEl("div", { style: "margin-top:4px;font-size:11px;", text: "Referenced component or command was removed. Delete this step or restore the component." }),
      ])
    );
    return;
  }

  if (!step.args) step.args = {};
  const effectTextEl = makeEl("div", { style: "opacity:0.78;margin-top:4px;", text: formatStepEffectText(cmd, step.args) });
  container.appendChild(
    makeEl("div", { className: "preview-card" }, [
      makeEl("div", { style: "display:flex;justify-content:space-between;align-items:center;" }, [
        makeEl("strong", { text: comp.name + "." + cmd.name }),
        makeEl("span", { className: "subsys-badge " + comp.subsystem, text: comp.subsystem }),
      ]),
      effectTextEl,
      cmd.pointingEffect
        ? makeEl("div", { style: "opacity:0.78;", text: "ADCS: " + cmd.pointingEffect.pointing })
        : null,
    ])
  );
  container.appendChild(delayGroup);

  (cmd.parameters || []).forEach((p) => {
    const curVal = step.args[p.name] !== undefined ? step.args[p.name] : p.default;
    const grp = makeEl("div", { className: "field-group" });
    grp.appendChild(
      makeEl("label", { className: "field-label" }, [
        makeEl("span", { text: p.name }),
        makeEl("span", { style: "opacity:0.65;", text: p.unit || p.type }),
      ])
    );
    if (p.type === "enum") {
      grp.appendChild(
        makeEl(
          "select",
          {
            className: "studio-select",
            onChange: (ev) => {
              step.args[p.name] = ev.target.value;
              ctrl.markDirty({ deferStatus: true });
              ctrl.render();
            },
          },
          (p.enumValues || []).map((v) =>
            makeEl("option", { value: v, text: v, selected: String(curVal) === v })
          )
        )
      );
    } else if (p.type === "boolean") {
      grp.appendChild(
        makeEl("label", { style: "display:flex;align-items:center;gap:6px;font-size:12px;" }, [
          makeEl("input", {
            type: "checkbox",
            checked: Boolean(curVal),
            onChange: (ev) => {
              step.args[p.name] = Boolean(ev.target.checked);
              ctrl.markDirty({ deferStatus: true });
              ctrl.render();
            },
          }),
          makeEl("span", { text: curVal ? "true" : "false" }),
        ])
      );
    } else if (p.type === "float" || p.type === "integer") {
      const hasBounds = p.min !== null && p.min !== undefined && p.max !== null && p.max !== undefined;
      let rangeEl = null;
      let numEl = null;
      if (hasBounds) {
        rangeEl = makeEl("input", {
          type: "range",
          style: "width:100%;",
          min: p.min,
          max: p.max,
          step: p.type === "integer" ? 1 : (p.max - p.min > 100 ? 1 : 0.1),
          value: Number(curVal) || 0,
          onInput: (ev) => {
            const parsed = p.type === "integer" ? parseInt(ev.target.value, 10) : parseFloat(ev.target.value);
            step.args[p.name] = parsed;
            if (numEl) numEl.value = String(parsed);
            effectTextEl.textContent = formatStepEffectText(cmd, step.args);
            ctrl.markDirty();
          },
          onChange: () => {
            ctrl.render();
          },
        });
        grp.appendChild(rangeEl);
      }
      numEl = makeEl("input", {
        type: "number",
        className: "studio-input",
        step: p.type === "integer" ? 1 : "any",
        value: curVal === null || curVal === undefined ? 0 : curVal,
        onInput: (ev) => {
          const parsed = p.type === "integer" ? parseInt(ev.target.value, 10) : parseFloat(ev.target.value);
          step.args[p.name] = Number.isFinite(parsed) ? parsed : ev.target.value;
          if (rangeEl && Number.isFinite(parsed)) rangeEl.value = String(parsed);
          effectTextEl.textContent = formatStepEffectText(cmd, step.args);
          ctrl.markDirty();
        },
        onChange: () => {
          ctrl.render();
        },
      });
      grp.appendChild(numEl);
      const stepErr = issues.find(
        (it) => it.macroId === macro.id && it.stepId === step.stepId && it.message.indexOf(p.name) >= 0
      );
      if (stepErr) {
        grp.appendChild(makeEl("div", { className: "field-error", text: stepErr.message }));
      }
    } else {
      grp.appendChild(
        makeEl("input", {
          type: "text",
          className: "studio-input",
          value: curVal || "",
          onInput: (ev) => {
            step.args[p.name] = ev.target.value;
            ctrl.markDirty();
          },
        })
      );
    }
    container.appendChild(grp);
  });

  container.appendChild(
    makeEl("div", { className: "field-group" }, [
      makeEl("label", { className: "field-label", text: "Operator Notes" }),
      makeEl("input", {
        type: "text",
        className: "studio-input",
        value: step.notes || "",
        onInput: (ev) => {
          step.notes = ev.target.value;
          ctrl.markDirty();
        },
      }),
    ])
  );
}

function renderLiveOutputTab(ctrl, container) {
  clearNode(container);
  const fmt = ctrl.state.outputFormat || "json";
  const text = ctrl.computeOutputText(fmt);

  container.appendChild(
    makeEl(
      "div",
      { className: "output-tabs" },
      [
        ["json", "Studio JSON"],
        ["seq", "Flight .seq"],
        ["yaml", "YAML"],
      ].map(([key, label]) =>
        makeEl("button", {
          type: "button",
          className: "btn-sm " + (fmt === key ? "btn-accent" : "btn-ghost"),
          text: label,
          onClick: () => {
            ctrl.state.outputFormat = key;
            renderLiveOutputTab(ctrl, container);
          },
        })
      )
    )
  );

  container.appendChild(
    makeEl("div", { style: "display:flex;gap:6px;margin-bottom:8px;" }, [
      makeEl("button", {
        type: "button",
        className: "btn-sm btn-ghost",
        text: "Copy",
        onClick: () => copyText(text, (ok) => ctrl.showToast(ok ? "Copied to clipboard" : "Copy unavailable")),
      }),
      makeEl("button", {
        type: "button",
        className: "btn-sm btn-ghost",
        text: "Download",
        onClick: () => {
          const ext = fmt === "json" ? "json" : fmt === "seq" ? "seq" : "yaml";
          triggerDownload("basanova_studio." + ext, text, "text/plain;charset=utf-8");
          ctrl.showToast("Downloaded basanova_studio." + ext);
        },
      }),
      makeEl("button", {
        type: "button",
        className: "btn-sm btn-ghost",
        text: "Import JSON",
        onClick: () => {
          ctrl.state.importOpen = !ctrl.state.importOpen;
          renderLiveOutputTab(ctrl, container);
        },
      }),
    ])
  );

  if (ctrl.state.importOpen) {
    const ta = makeEl("textarea", {
      className: "studio-textarea",
      rows: 6,
      placeholder: "Paste Studio JSON payload here...",
    });
    container.appendChild(
      makeEl("div", { className: "preview-card" }, [
        ta,
        makeEl("div", { style: "display:flex;justify-content:flex-end;gap:6px;margin-top:6px;" }, [
          makeEl("button", {
            type: "button",
            className: "btn-sm btn-primary",
            text: "Load JSON",
            onClick: () => {
              try {
                const parsed = JSON.parse(ta.value);
                if (!Array.isArray(parsed.components) || !Array.isArray(parsed.macros)) {
                  throw new Error("Expected components[] and macros[] arrays.");
                }
                parsed.macros.forEach((m) => {
                  (m.steps || []).forEach((s) => {
                    if (s.delaySec === undefined && s.delaySeconds !== undefined) {
                      s.delaySec = Number(s.delaySeconds) || 0;
                    }
                  });
                });
                ctrl.state.workspace = parsed;
                ctrl.state.importOpen = false;
                ctrl.state.selection = null;
                ctrl.markDirty({ deferStatus: true });
                ctrl.render();
                ctrl.showToast("Imported Studio JSON");
              } catch (err) {
                ctrl.showToast("Import error: " + err.message);
              }
            },
          }),
        ]),
      ])
    );
  }

  container.appendChild(makeEl("pre", { className: "code-preview", text: text }));
}
