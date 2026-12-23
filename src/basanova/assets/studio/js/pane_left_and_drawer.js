/* Left pane: searchable subsystem component tree, draggable command/macro pills, and Add/Edit drawer. */

function renderLeftPane(ctrl) {
  const pool = ctrl.dom.poolBody;
  clearNode(pool);
  const ws = ctrl.state.workspace;
  const query = String(ctrl.state.searchQuery || "").trim().toLowerCase();

  // Group components by subsystem
  const groups = {};
  (ws.components || []).forEach((comp) => {
    const subsys = comp.subsystem || "Custom";
    const matchesComp =
      !query ||
      comp.name.toLowerCase().indexOf(query) >= 0 ||
      subsys.toLowerCase().indexOf(query) >= 0 ||
      String(comp.apid).indexOf(query) >= 0;
    const matchingCmds = (comp.commands || []).filter((cmd) => {
      if (!query || matchesComp) return true;
      return cmd.name.toLowerCase().indexOf(query) >= 0;
    });
    if (!matchesComp && matchingCmds.length === 0) return;
    if (!groups[subsys]) groups[subsys] = [];
    groups[subsys].push({ comp, cmds: matchingCmds });
  });

  const orderedSubsys = Object.keys(groups).sort((a, b) => {
    const ia = DEFAULT_SUBSYSTEMS.indexOf(a);
    const ib = DEFAULT_SUBSYSTEMS.indexOf(b);
    if (ia >= 0 && ib >= 0) return ia - ib;
    if (ia >= 0) return -1;
    if (ib >= 0) return 1;
    return a.localeCompare(b);
  });

  if (orderedSubsys.length === 0) {
    pool.appendChild(makeEl("div", { className: "empty-hint", text: "No matching components." }));
  }

  orderedSubsys.forEach((subsys) => {
    const isCollapsed = Boolean(ctrl.state.collapsedSubsystems[subsys]) && !query;
    const groupEl = makeEl("div", { className: "subsys-group" });
    const header = makeEl(
      "button",
      {
        type: "button",
        className: "subsys-header",
        onClick: () => {
          ctrl.state.collapsedSubsystems[subsys] = !isCollapsed;
          ctrl.render();
        },
      },
      [
        makeEl("span", { text: (isCollapsed ? "▸ " : "▾ ") + subsys }),
        makeEl("span", { className: "subsys-badge " + subsys, text: String(groups[subsys].length) }),
      ]
    );
    groupEl.appendChild(header);

    if (!isCollapsed) {
      groups[subsys].forEach(({ comp, cmds }) => {
        const compOpen = Boolean(ctrl.state.expandedComponents[comp.id]) || Boolean(query);
        const isSel =
          ctrl.state.selection &&
          ctrl.state.selection.kind === "component" &&
          ctrl.state.selection.componentId === comp.id;
        const compNode = makeEl("div", { className: "comp-node" });
        const row = makeEl("div", { className: "comp-row" }, [
          makeEl(
            "button",
            {
              type: "button",
              className: "comp-toggle" + (isSel ? " selected" : ""),
              onClick: () => {
                ctrl.state.expandedComponents[comp.id] = !compOpen;
                ctrl.state.selection = { kind: "component", componentId: comp.id };
                ctrl.state.rightTab = "inspector";
                ctrl.render();
              },
            },
            [
              makeEl("span", { text: compOpen ? "▾" : "▸" }),
              makeEl("span", { text: comp.name }),
            ]
          ),
          makeEl("span", { className: "apid-chip", text: "A" + comp.apid }),
          makeEl("span", { className: "apid-chip", text: Number(comp.idleWatts || 0) + "W" }),
          makeEl(
            "button",
            {
              type: "button",
              className: "btn-sm btn-ghost",
              title: "Edit component schema",
              text: "Edit",
              onClick: () => ctrl.openComponentDrawer(comp.id),
            }
          ),
        ]);
        compNode.appendChild(row);

        if (compOpen) {
          const listEl = makeEl("div", { className: "cmd-list" });
          cmds.forEach((cmd) => {
            const sig =
              cmd.name +
              "(" +
              (cmd.parameters || []).map((p) => p.name).join(", ") +
              ")";
            const pill = makeEl(
              "div",
              {
                className: "cmd-pill",
                draggable: true,
                title: "Drag into sequence or click + to insert",
                onDragStart: (ev) => {
                  ctrl.state.dragPayload = { kind: "command", componentId: comp.id, commandId: cmd.id };
                  if (ev.dataTransfer) {
                    ev.dataTransfer.setData("text/plain", JSON.stringify(ctrl.state.dragPayload));
                    ev.dataTransfer.effectAllowed = "copy";
                  }
                },
                onDragEnd: () => {
                  ctrl.state.dragPayload = null;
                },
              },
              [
                makeEl("span", { text: sig }),
                makeEl("button", {
                  type: "button",
                  className: "cmd-pill-add",
                  title: "Insert step into active macro",
                  text: "+",
                  onClick: () => ctrl.insertCommandStep(comp.id, cmd.id),
                }),
              ]
            );
            listEl.appendChild(pill);
          });
          if (cmds.length === 0) {
            listEl.appendChild(makeEl("span", { className: "empty-hint", text: "No commands defined." }));
          }
          compNode.appendChild(listEl);
        }
        groupEl.appendChild(compNode);
      });
    }
    pool.appendChild(groupEl);
  });

  // Saved Macros pool
  pool.appendChild(makeEl("div", { className: "pool-section-label", text: "Saved Macros (RTS)" }));
  const macroMatches = (ws.macros || []).filter((m) => {
    if (!query) return true;
    return m.name.toLowerCase().indexOf(query) >= 0 || m.id.toLowerCase().indexOf(query) >= 0;
  });
  macroMatches.forEach((m) => {
    const isActive = m.id === ws.activeMacroId;
    const pill = makeEl(
      "div",
      {
        className: "macro-pill" + (isActive ? " active" : ""),
        draggable: true,
        title: "Click to edit; drag into RTS sequence (nest) or ATS timeline (schedule)",
        onClick: () => {
          ctrl.state.workspace.activeMacroId = m.id;
          ctrl.state.selection = null;
          ctrl.render();
        },
        onDragStart: (ev) => {
          ctrl.state.dragPayload = { kind: "macro", macroId: m.id };
          if (ev.dataTransfer) {
            ev.dataTransfer.setData("text/plain", JSON.stringify(ctrl.state.dragPayload));
            ev.dataTransfer.effectAllowed = "copy";
          }
        },
        onDragEnd: () => {
          ctrl.state.dragPayload = null;
        },
      },
      [
        makeEl("span", { className: "macro-pill-name", text: m.name }),
        makeEl("div", { style: "display:flex;gap:4px;align-items:center;" }, [
          makeEl("span", { className: "apid-chip", text: (m.steps || []).length + " steps" }),
          makeEl("button", {
            type: "button",
            className: "cmd-pill-add",
            title: "Schedule onto timeline",
            text: "⏱",
            onClick: (ev) => {
              ev.stopPropagation();
              ctrl.addMacroPlacement(m.id, 0, "all");
            },
          }),
        ]),
      ]
    );
    pool.appendChild(pill);
  });
}

function renderComponentDrawer(ctrl) {
  const drawer = ctrl.dom.compDrawer;
  const backdrop = ctrl.dom.drawerBackdrop;
  const draft = ctrl.state.drawerDraft;
  if (!draft) {
    drawer.classList.add("hidden");
    backdrop.classList.add("hidden");
    clearNode(drawer);
    return;
  }
  backdrop.classList.remove("hidden");
  drawer.classList.remove("hidden");
  clearNode(drawer);

  const isNew = !ctrl.state.drawerOriginalId;
  drawer.appendChild(
    makeEl("div", { className: "drawer-head" }, [
      makeEl("strong", { text: isNew ? "Add Spacecraft Component" : "Edit Component: " + draft.name }),
      makeEl("button", {
        type: "button",
        className: "btn-sm btn-ghost",
        text: "Close",
        onClick: () => ctrl.closeComponentDrawer(),
      }),
    ])
  );

  const body = makeEl("div", { className: "drawer-body" });
  body.appendChild(
    makeEl("div", { className: "row-2" }, [
      makeEl("div", { className: "field-group" }, [
        makeEl("label", { className: "field-label", text: "Component Name" }),
        makeEl("input", {
          type: "text",
          className: "studio-input",
          value: draft.name,
          onInput: (ev) => {
            draft.name = ev.target.value;
          },
        }),
      ]),
      makeEl("div", { className: "field-group" }, [
        makeEl("label", { className: "field-label", text: "Subsystem" }),
        makeEl(
          "select",
          {
            className: "studio-select",
            onChange: (ev) => {
              draft.subsystem = ev.target.value;
            },
          },
          DEFAULT_SUBSYSTEMS.map((s) =>
            makeEl("option", { value: s, text: s, selected: draft.subsystem === s })
          )
        ),
      ]),
    ])
  );

  body.appendChild(
    makeEl("div", { className: "row-3" }, [
      makeEl("div", { className: "field-group" }, [
        makeEl("label", { className: "field-label", text: "APID (0-2047)" }),
        makeEl("input", {
          type: "number",
          className: "studio-input",
          min: 0,
          max: 2047,
          value: draft.apid,
          onInput: (ev) => {
            draft.apid = Math.max(0, Math.min(2047, parseInt(ev.target.value, 10) || 0));
          },
        }),
      ]),
      makeEl("div", { className: "field-group" }, [
        makeEl("label", { className: "field-label", text: "Idle Power (W)" }),
        makeEl("input", {
          type: "number",
          className: "studio-input",
          min: 0,
          step: 0.5,
          value: draft.idleWatts,
          onInput: (ev) => {
            draft.idleWatts = Math.max(0, parseFloat(ev.target.value) || 0);
          },
        }),
      ]),
      makeEl("div", { className: "field-group" }, [
        makeEl("label", { className: "field-label", text: "Eclipse W (opt)" }),
        makeEl("input", {
          type: "number",
          className: "studio-input",
          min: 0,
          step: 0.5,
          value: draft.eclipseWatts === null || draft.eclipseWatts === undefined ? "" : draft.eclipseWatts,
          onInput: (ev) => {
            draft.eclipseWatts = ev.target.value === "" ? null : Math.max(0, parseFloat(ev.target.value) || 0);
          },
        }),
      ]),
    ])
  );

  body.appendChild(
    makeEl("div", { className: "field-group" }, [
      makeEl("label", { className: "field-label", text: "Description" }),
      makeEl("input", {
        type: "text",
        className: "studio-input",
        value: draft.description || "",
        onInput: (ev) => {
          draft.description = ev.target.value;
        },
      }),
    ])
  );

  body.appendChild(
    makeEl("div", { className: "pane-head", style: "padding:6px 0;" }, [
      makeEl("span", { className: "pane-title", text: "Available Commands" }),
      makeEl("button", {
        type: "button",
        className: "btn-sm btn-accent",
        text: "+ Add Command",
        onClick: () => {
          const existing = new Set((draft.commands || []).map((c) => c.id));
          draft.commands.push({
            id: uniqueId("cmd_custom", existing),
            name: "NewCommand",
            description: "",
            parameters: [],
            powerEffect: {
              baseWatts: Number(draft.idleWatts) || 0,
              modeName: null,
              modeParam: null,
              modeWattsMap: {},
              scaleParam: null,
              wattsPerUnit: 0,
              durationSec: null,
              durationParam: null,
            },
            pointingEffect: null,
          });
          renderComponentDrawer(ctrl);
        },
      }),
    ])
  );

  (draft.commands || []).forEach((cmd, cIdx) => {
    const card = makeEl("div", { className: "drawer-card" });
    card.appendChild(
      makeEl("div", { className: "row-2" }, [
        makeEl("div", { className: "field-group" }, [
          makeEl("label", { className: "field-label", text: "Command Name" }),
          makeEl("input", {
            type: "text",
            className: "studio-input",
            value: cmd.name,
            onInput: (ev) => {
              cmd.name = ev.target.value;
            },
          }),
        ]),
        makeEl("div", { style: "display:flex;align-items:flex-end;justify-content:flex-end;padding-bottom:10px;" }, [
          makeEl("button", {
            type: "button",
            className: "btn-sm btn-danger",
            text: "Remove Cmd",
            onClick: () => {
              draft.commands.splice(cIdx, 1);
              renderComponentDrawer(ctrl);
            },
          }),
        ]),
      ])
    );

    const pw = cmd.powerEffect || { baseWatts: 0, scaleParam: null, wattsPerUnit: 0, durationSec: null };
    card.appendChild(
      makeEl("div", { className: "row-3" }, [
        makeEl("div", { className: "field-group" }, [
          makeEl("label", { className: "field-label", text: "Base W" }),
          makeEl("input", {
            type: "number",
            className: "studio-input",
            min: 0,
            step: 0.5,
            value: pw.baseWatts,
            onInput: (ev) => {
              if (!cmd.powerEffect) {
                cmd.powerEffect = {
                  baseWatts: 0,
                  modeName: null,
                  modeParam: null,
                  modeWattsMap: {},
                  scaleParam: null,
                  wattsPerUnit: 0,
                  durationSec: null,
                  durationParam: null,
                };
              }
              cmd.powerEffect.baseWatts = Math.max(0, parseFloat(ev.target.value) || 0);
            },
          }),
        ]),
        makeEl("div", { className: "field-group" }, [
          makeEl("label", { className: "field-label", text: "Duration s (opt)" }),
          makeEl("input", {
            type: "number",
            className: "studio-input",
            min: 0,
            step: 1,
            value: pw.durationSec === null || pw.durationSec === undefined ? "" : pw.durationSec,
            onInput: (ev) => {
              if (!cmd.powerEffect) return;
              cmd.powerEffect.durationSec =
                ev.target.value === "" ? null : Math.max(0, parseFloat(ev.target.value) || 0);
            },
          }),
        ]),
        makeEl("div", { className: "field-group" }, [
          makeEl("label", { className: "field-label", text: "W per unit" }),
          makeEl("input", {
            type: "number",
            className: "studio-input",
            step: 0.001,
            value: pw.wattsPerUnit || 0,
            onInput: (ev) => {
              if (!cmd.powerEffect) return;
              cmd.powerEffect.wattsPerUnit = parseFloat(ev.target.value) || 0;
            },
          }),
        ]),
      ])
    );

    const ptVal = cmd.pointingEffect ? cmd.pointingEffect.pointing : "none";
    card.appendChild(
      makeEl("div", { className: "row-2" }, [
        makeEl("div", { className: "field-group" }, [
          makeEl("label", { className: "field-label", text: "Scale Param (opt)" }),
          makeEl("input", {
            type: "text",
            className: "studio-input",
            placeholder: "e.g. rpm",
            value: pw.scaleParam || "",
            onInput: (ev) => {
              if (!cmd.powerEffect) return;
              cmd.powerEffect.scaleParam = ev.target.value.trim() || null;
            },
          }),
        ]),
        makeEl("div", { className: "field-group" }, [
          makeEl("label", { className: "field-label", text: "ADCS Pointing" }),
          makeEl(
            "select",
            {
              className: "studio-select",
              onChange: (ev) => {
                const mode = ev.target.value;
                if (mode === "none") {
                  cmd.pointingEffect = null;
                } else {
                  cmd.pointingEffect = {
                    pointing: mode,
                    boresight: mode === "ground_target" ? "camera" : "panel",
                    boresightParam: null,
                    offSunDeg: mode === "off_sun" ? 30 : 0,
                    offSunParam: null,
                    targetLonDeg: null,
                    targetLonParam: null,
                    targetLatDeg: 0,
                    targetLatParam: null,
                    useCustomCoordsParam: null,
                    durationSec: pw.durationSec || null,
                    durationParam: null,
                  };
                }
              },
            },
            ["none", "sun", "nadir", "ground_target", "off_sun", "slew"].map((m) =>
              makeEl("option", { value: m, text: m, selected: ptVal === m })
            )
          ),
        ]),
      ])
    );

    // Parameters list
    const paramsHead = makeEl("div", { style: "display:flex;justify-content:space-between;align-items:center;margin:4px 0;" }, [
      makeEl("span", { style: "font-size:11px;font-weight:700;opacity:0.75;", text: "Parameters" }),
      makeEl("button", {
        type: "button",
        className: "btn-sm btn-ghost",
        text: "+ Param",
        onClick: () => {
          cmd.parameters = cmd.parameters || [];
          cmd.parameters.push({
            name: "param_" + (cmd.parameters.length + 1),
            type: "float",
            unit: "",
            default: 0,
            min: null,
            max: null,
            enumValues: [],
            description: "",
          });
          renderComponentDrawer(ctrl);
        },
      }),
    ]);
    card.appendChild(paramsHead);

    (cmd.parameters || []).forEach((p, pIdx) => {
      card.appendChild(
        makeEl("div", { className: "row-3", style: "margin-bottom:4px;align-items:center;" }, [
          makeEl("input", {
            type: "text",
            className: "studio-input",
            placeholder: "name",
            value: p.name,
            onInput: (ev) => {
              p.name = ev.target.value;
            },
          }),
          makeEl(
            "select",
            {
              className: "studio-select",
              onChange: (ev) => {
                p.type = ev.target.value;
                renderComponentDrawer(ctrl);
              },
            },
            ["float", "integer", "boolean", "enum", "string"].map((t) =>
              makeEl("option", { value: t, text: t, selected: p.type === t })
            )
          ),
          makeEl("div", { style: "display:flex;gap:3px;" }, [
            makeEl("input", {
              type: "text",
              className: "studio-input",
              placeholder: "unit",
              value: p.unit || "",
              onInput: (ev) => {
                p.unit = ev.target.value;
              },
            }),
            makeEl("button", {
              type: "button",
              className: "btn-sm btn-danger",
              text: "×",
              onClick: () => {
                cmd.parameters.splice(pIdx, 1);
                renderComponentDrawer(ctrl);
              },
            }),
          ]),
        ])
      );
      if (p.type === "enum") {
        card.appendChild(
          makeEl("input", {
            type: "text",
            className: "studio-input",
            style: "margin-bottom:4px;",
            placeholder: "Enum values (comma-separated, e.g. off,low,high)",
            value: (p.enumValues || []).join(","),
            onInput: (ev) => {
              p.enumValues = ev.target.value
                .split(",")
                .map((x) => x.trim())
                .filter(Boolean);
              if (p.enumValues.length && p.enumValues.indexOf(String(p.default)) < 0) {
                p.default = p.enumValues[0];
              }
            },
          })
        );
      } else if (p.type === "float" || p.type === "integer") {
        card.appendChild(
          makeEl("div", { className: "row-3", style: "margin-bottom:5px;" }, [
            makeEl("input", {
              type: "number",
              className: "studio-input",
              placeholder: "min",
              value: p.min === null || p.min === undefined ? "" : p.min,
              onInput: (ev) => {
                p.min = ev.target.value === "" ? null : parseFloat(ev.target.value);
              },
            }),
            makeEl("input", {
              type: "number",
              className: "studio-input",
              placeholder: "max",
              value: p.max === null || p.max === undefined ? "" : p.max,
              onInput: (ev) => {
                p.max = ev.target.value === "" ? null : parseFloat(ev.target.value);
              },
            }),
            makeEl("input", {
              type: "number",
              className: "studio-input",
              placeholder: "default",
              value: p.default === null || p.default === undefined ? 0 : p.default,
              onInput: (ev) => {
                p.default = parseFloat(ev.target.value) || 0;
              },
            }),
          ])
        );
      }
    });

    body.appendChild(card);
  });

  drawer.appendChild(body);
  drawer.appendChild(
    makeEl("div", { className: "drawer-foot" }, [
      isNew
        ? makeEl("span", {})
        : makeEl("button", {
            type: "button",
            className: "btn-danger",
            text: "Delete Component",
            onClick: () => ctrl.deleteComponent(ctrl.state.drawerOriginalId),
          }),
      makeEl("div", { style: "display:flex;gap:8px;" }, [
        makeEl("button", {
          type: "button",
          className: "btn-ghost",
          text: "Cancel",
          onClick: () => ctrl.closeComponentDrawer(),
        }),
        makeEl("button", {
          type: "button",
          className: "btn-primary",
          text: isNew ? "Create Component" : "Save Component",
          onClick: () => ctrl.saveComponentDrawer(),
        }),
      ]),
    ])
  );
}
