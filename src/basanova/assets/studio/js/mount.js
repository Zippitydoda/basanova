/* CCv2 mount entrypoint defining mountStudio(component). */

function mountStudio(component) {
  const { data, parentElement, setStateValue, setTriggerValue } = component;
  const root = parentElement.querySelector('[data-role="root"]');
  if (!root) return () => {};

  if (parentElement.__basanovaStudio) {
    parentElement.__basanovaStudio.updateData(data);
    return parentElement.__basanovaStudio.cleanup;
  }

  const dom = {
    root,
    validationPill: parentElement.querySelector('[data-role="validation-pill"]'),
    dirtyPill: parentElement.querySelector('[data-role="dirty-pill"]'),
    validationBanner: parentElement.querySelector('[data-role="validation-banner"]'),
    btnApply: parentElement.querySelector('[data-role="btn-apply"]'),
    btnResetDraft: parentElement.querySelector('[data-role="btn-reset-draft"]'),
    btnAddComp: parentElement.querySelector('[data-role="btn-add-comp"]'),
    poolSearch: parentElement.querySelector('[data-role="pool-search"]'),
    poolBody: parentElement.querySelector('[data-role="pool-body"]'),
    centerRts: parentElement.querySelector('[data-role="center-rts"]'),
    centerAts: parentElement.querySelector('[data-role="center-ats"]'),
    miniStrip: parentElement.querySelector('[data-role="mini-strip"]'),
    inspectorBody: parentElement.querySelector('[data-role="inspector-body"]'),
    outputBody: parentElement.querySelector('[data-role="output-body"]'),
    drawerBackdrop: parentElement.querySelector('[data-role="drawer-backdrop"]'),
    compDrawer: parentElement.querySelector('[data-role="comp-drawer"]'),
    toast: parentElement.querySelector('[data-role="toast"]'),
    viewBtns: Array.from(parentElement.querySelectorAll("[data-view]")),
    rtabBtns: Array.from(parentElement.querySelectorAll("[data-rtab]")),
  };

  let toastTimer = null;
  let draftTimer = null;
  const cancelDraftSave = () => {
    if (draftTimer) {
      clearTimeout(draftTimer);
      draftTimer = null;
    }
  };
  const scheduleDraftSave = () => {
    cancelDraftSave();
    draftTimer = setTimeout(() => {
      draftTimer = null;
      safeWriteDraft(ctrl.draftKey(), { rev: state.presetRevision, workspace: state.workspace });
    }, 200);
  };
  const initData = data || {};
  const initPresetKey = initData.presetKey || "default";
  const initRev = initData.presetRevision || 0;
  const savedDraft = safeReadDraft("basanova_studio_v1_" + initPresetKey);
  const useSaved = savedDraft && savedDraft.rev === initRev && savedDraft.workspace;

  const state = {
    presetKey: initPresetKey,
    presetRevision: initRev,
    baselineWorkspace: deepClone(initData.workspace || { epochUtc: "2026-01-01T00:00:00Z", components: [], macros: [], placements: [], activeMacroId: "" }),
    workspace: useSaved
      ? deepClone(savedDraft.workspace)
      : deepClone(initData.workspace || { epochUtc: "2026-01-01T00:00:00Z", components: [], macros: [], placements: [], activeMacroId: "" }),
    orbitContext: initData.orbitContext || { periodSec: 5676, numOrbits: 1, totalSec: 5676, eclipseBands: [] },
    dirty: Boolean(useSaved),
    searchQuery: "",
    collapsedSubsystems: {},
    expandedComponents: {},
    expandedNested: {},
    centerView: "rts",
    rightTab: "inspector",
    outputFormat: "json",
    miniStripOpen: true,
    slashOpen: false,
    slashQuery: "",
    slashIndex: 0,
    editingDelayStepId: null,
    selection: null,
    dragPayload: null,
    drawerOriginalId: null,
    drawerDraft: null,
    importOpen: false,
  };

  const ctrl = {
    dom,
    state,
    draftKey() {
      return "basanova_studio_v1_" + state.presetKey;
    },
    showToast(msg) {
      dom.toast.textContent = msg;
      dom.toast.classList.remove("hidden");
      if (toastTimer) clearTimeout(toastTimer);
      toastTimer = setTimeout(() => dom.toast.classList.add("hidden"), 2400);
    },
    markDirty(opts) {
      state.dirty = true;
      scheduleDraftSave();
      if (!(opts && opts.deferStatus)) {
        ctrl.updateStatusAndOutputs();
      }
    },
    computeOutputText(fmt) {
      if (fmt === "seq") return buildFlightSeqText(state.workspace, state.orbitContext);
      if (fmt === "yaml") return buildBasanovaYamlText(state.workspace, state.orbitContext);
      return buildStudioJsonText(state.workspace);
    },
    updateStatusAndOutputs() {
      const issues = validateWorkspace(state.workspace, state.orbitContext);
      const errors = issues.filter((i) => i.severity === "error");
      const warns = issues.filter((i) => i.severity === "warning");
      dom.validationPill.className = "status-pill " + (errors.length ? "err" : warns.length ? "warn" : "ok");
      dom.validationPill.textContent = errors.length
        ? errors.length + " error" + (errors.length === 1 ? "" : "s")
        : warns.length
        ? warns.length + " warning" + (warns.length === 1 ? "" : "s")
        : "0 errors";
      dom.dirtyPill.classList.toggle("hidden", !state.dirty);
      dom.btnApply.disabled = errors.length > 0;

      clearNode(dom.validationBanner);
      dom.validationBanner.classList.toggle("hidden", issues.length === 0);
      issues.slice(0, 8).forEach((it) => {
        dom.validationBanner.appendChild(
          makeEl("button", {
            type: "button",
            className: "val-chip" + (it.severity === "warning" ? " warn" : ""),
            text: it.message,
            onClick: () => {
              if (it.macroId) {
                state.workspace.activeMacroId = it.macroId;
                state.centerView = "rts";
              }
              if (it.stepId && it.macroId) {
                state.selection = { kind: "step", macroId: it.macroId, stepId: it.stepId };
                state.rightTab = "inspector";
              } else if (it.placementId) {
                state.centerView = "ats";
                state.selection = { kind: "placement", placementId: it.placementId };
                state.rightTab = "inspector";
              }
              ctrl.render();
            },
          })
        );
      });
      if (state.rightTab === "output") {
        renderLiveOutputTab(ctrl, dom.outputBody);
      }
      return issues;
    },
    renderSlashPopover(popoverEl, macroId) {
      clearNode(popoverEl);
      const q = state.slashQuery || "";
      const cands = getSlashCandidates(state.workspace, macroId, q);
      if (!state.slashOpen || cands.length === 0) {
        popoverEl.classList.add("hidden");
        return;
      }
      popoverEl.classList.remove("hidden");
      cands.forEach((cand, idx) => {
        const isActive = idx === Math.max(0, Math.min(cands.length - 1, state.slashIndex || 0));
        popoverEl.appendChild(
          makeEl(
            "button",
            {
              type: "button",
              className: "slash-item" + (isActive ? " active" : ""),
              onClick: () => {
                if (cand.kind === "command") {
                  ctrl.insertCommandStep(cand.componentId, cand.commandId);
                } else {
                  ctrl.insertMacroStep(cand.macroId);
                }
                state.slashQuery = "";
                state.slashIndex = 0;
                state.slashOpen = false;
                ctrl.render();
              },
            },
            [makeEl("span", { text: cand.label }), makeEl("span", { className: "apid-chip", text: cand.hint })]
          )
        );
      });
    },
    insertCommandStep(componentId, commandId, insertIdx) {
      const ws = state.workspace;
      const macroMap = getMacroMap(ws);
      const macro = macroMap[ws.activeMacroId];
      if (!macro) return;
      const comp = getCompMap(ws)[componentId];
      const cmd = getCmdById(comp, commandId);
      const ids = new Set((macro.steps || []).map((s) => s.stepId));
      const step = {
        stepId: uniqueId("step_" + (macro.steps.length + 1), ids),
        delaySec: 0,
        kind: "command",
        componentId,
        commandId,
        args: defaultArgsForCommand(cmd),
        subMacroId: null,
        notes: "",
      };
      const pos = insertIdx === undefined ? macro.steps.length : Math.max(0, Math.min(macro.steps.length, insertIdx));
      macro.steps.splice(pos, 0, step);
      state.selection = { kind: "step", macroId: macro.id, stepId: step.stepId };
      state.rightTab = "inspector";
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    insertMacroStep(subMacroId, insertIdx) {
      const ws = state.workspace;
      const macroMap = getMacroMap(ws);
      const macro = macroMap[ws.activeMacroId];
      if (!macro) return;
      if (wouldCreateCycle(macroMap, macro.id, subMacroId)) {
        ctrl.showToast("Blocked: would create circular macro reference");
        return;
      }
      const ids = new Set((macro.steps || []).map((s) => s.stepId));
      const step = {
        stepId: uniqueId("step_" + (macro.steps.length + 1), ids),
        delaySec: 0,
        kind: "macro",
        componentId: null,
        commandId: null,
        args: {},
        subMacroId,
        notes: "",
      };
      const pos = insertIdx === undefined ? macro.steps.length : Math.max(0, Math.min(macro.steps.length, insertIdx));
      macro.steps.splice(pos, 0, step);
      state.selection = { kind: "step", macroId: macro.id, stepId: step.stepId };
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    moveStep(macroId, fromIdx, toIdx) {
      const macro = getMacroMap(state.workspace)[macroId];
      if (!macro || fromIdx === toIdx || fromIdx < 0 || fromIdx >= macro.steps.length) return;
      const target = Math.max(0, Math.min(macro.steps.length - 1, toIdx));
      const moved = macro.steps.splice(fromIdx, 1)[0];
      macro.steps.splice(target, 0, moved);
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    deleteStep(macroId, stepId) {
      const macro = getMacroMap(state.workspace)[macroId];
      if (!macro) return;
      macro.steps = macro.steps.filter((s) => s.stepId !== stepId);
      if (state.selection && state.selection.stepId === stepId) state.selection = null;
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    handleRtsDrop(insertIdx) {
      const p = state.dragPayload;
      if (!p) return;
      if (p.kind === "command") {
        ctrl.insertCommandStep(p.componentId, p.commandId, insertIdx);
      } else if (p.kind === "macro") {
        ctrl.insertMacroStep(p.macroId, insertIdx);
      } else if (p.kind === "reorder") {
        const adj = p.fromIndex < insertIdx ? insertIdx - 1 : insertIdx;
        ctrl.moveStep(p.macroId, p.fromIndex, adj);
      }
      state.dragPayload = null;
    },
    createMacro() {
      const ids = new Set((state.workspace.macros || []).map((m) => m.id));
      const id = uniqueId("macro_new", ids);
      state.workspace.macros.push({
        id,
        name: "NewMacro",
        description: "",
        triggerNotes: "",
        steps: [],
      });
      state.workspace.activeMacroId = id;
      state.selection = null;
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    duplicateMacro(macroId) {
      const src = getMacroMap(state.workspace)[macroId];
      if (!src) return;
      const ids = new Set((state.workspace.macros || []).map((m) => m.id));
      const copy = deepClone(src);
      copy.id = uniqueId(src.id + "_copy", ids);
      copy.name = src.name + " Copy";
      state.workspace.macros.push(copy);
      state.workspace.activeMacroId = copy.id;
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    deleteMacro(macroId) {
      state.workspace.macros = state.workspace.macros.filter((m) => m.id !== macroId);
      state.workspace.activeMacroId = state.workspace.macros.length ? state.workspace.macros[0].id : "";
      state.selection = null;
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    addMacroPlacement(macroId, startSec, orbitScope) {
      const ids = new Set((state.workspace.placements || []).map((p) => p.placementId));
      const macro = getMacroMap(state.workspace)[macroId];
      const plc = {
        placementId: uniqueId("plc_" + (state.workspace.placements.length + 1), ids),
        macroId,
        orbit: orbitScope || "all",
        startSec: Math.max(0, Number(startSec) || 0),
        enabled: true,
        label: macro ? macro.name : "Block",
      };
      state.workspace.placements.push(plc);
      state.selection = { kind: "placement", placementId: plc.placementId };
      state.centerView = "ats";
      state.rightTab = "inspector";
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    deletePlacement(placementId) {
      state.workspace.placements = state.workspace.placements.filter((p) => p.placementId !== placementId);
      if (state.selection && state.selection.placementId === placementId) state.selection = null;
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    openComponentDrawer(componentId) {
      if (componentId) {
        const src = getCompMap(state.workspace)[componentId];
        if (!src) return;
        state.drawerOriginalId = componentId;
        state.drawerDraft = deepClone(src);
      } else {
        state.drawerOriginalId = null;
        state.drawerDraft = {
          id: "",
          name: "NewComponent",
          subsystem: "Payload",
          apid: 601,
          description: "",
          idleWatts: 0,
          eclipseWatts: null,
          explicitDefault: false,
          commands: [],
        };
      }
      renderComponentDrawer(ctrl);
    },
    closeComponentDrawer() {
      state.drawerDraft = null;
      state.drawerOriginalId = null;
      renderComponentDrawer(ctrl);
    },
    saveComponentDrawer() {
      const draft = state.drawerDraft;
      if (!draft) return;
      draft.name = String(draft.name || "").trim() || "Component";
      if (!state.drawerOriginalId) {
        const ids = new Set((state.workspace.components || []).map((c) => c.id));
        draft.id = uniqueId(slugifyId(draft.name, "comp"), ids);
        state.workspace.components.push(draft);
      } else {
        const idx = state.workspace.components.findIndex((c) => c.id === state.drawerOriginalId);
        if (idx >= 0) state.workspace.components[idx] = draft;
      }
      state.expandedComponents[draft.id] = true;
      state.selection = { kind: "component", componentId: draft.id };
      ctrl.closeComponentDrawer();
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    deleteComponent(componentId) {
      state.workspace.components = state.workspace.components.filter((c) => c.id !== componentId);
      if (state.selection && state.selection.componentId === componentId) state.selection = null;
      ctrl.closeComponentDrawer();
      ctrl.markDirty({ deferStatus: true });
      ctrl.render();
    },
    applyAndSimulate() {
      const issues = validateWorkspace(state.workspace, state.orbitContext);
      if (issues.some((i) => i.severity === "error")) {
        ctrl.showToast("Fix validation errors before simulating");
        return false;
      }
      const payload = JSON.stringify(state.workspace);
      state.dirty = false;
      state.baselineWorkspace = deepClone(state.workspace);
      cancelDraftSave();
      safeClearDraft(ctrl.draftKey());
      setStateValue("workspace_json", payload);
      setTriggerValue("apply_ts", Date.now());
      ctrl.updateStatusAndOutputs();
      ctrl.showToast("Applying to Basilisk...");
      return true;
    },
    resetDraft() {
      cancelDraftSave();
      safeClearDraft(ctrl.draftKey());
      state.workspace = deepClone(state.baselineWorkspace);
      state.dirty = false;
      state.selection = null;
      ctrl.render();
      ctrl.showToast("Restored preset draft");
    },
    render() {
      dom.viewBtns.forEach((b) => b.classList.toggle("active", b.getAttribute("data-view") === state.centerView));
      dom.rtabBtns.forEach((b) => b.classList.toggle("active", b.getAttribute("data-rtab") === state.rightTab));
      dom.centerRts.classList.toggle("hidden", state.centerView !== "rts");
      dom.centerAts.classList.toggle("hidden", state.centerView !== "ats");

      const issues = ctrl.updateStatusAndOutputs();
      renderLeftPane(ctrl);
      if (state.centerView === "rts") {
        renderRtsPane(ctrl, issues);
      } else {
        renderAtsPane(ctrl, issues);
      }
      renderMiniStrip(ctrl);
      renderRightPane(ctrl, issues);
      renderComponentDrawer(ctrl);
    },
    updateData(nextData) {
      if (!nextData) return;
      state.orbitContext = nextData.orbitContext || state.orbitContext;
      const nextPreset = nextData.presetKey || state.presetKey;
      const nextRev = nextData.presetRevision || 0;
      if (nextPreset !== state.presetKey || nextRev !== state.presetRevision) {
        cancelDraftSave();
        safeClearDraft("basanova_studio_v1_" + state.presetKey);
        state.presetKey = nextPreset;
        state.presetRevision = nextRev;
        state.baselineWorkspace = deepClone(nextData.workspace || state.baselineWorkspace);
        state.workspace = deepClone(nextData.workspace || state.workspace);
        state.dirty = false;
        state.selection = null;
      }
      ctrl.render();
    },
  };

  // Wire static controls once per instance
  dom.btnApply.addEventListener("click", () => ctrl.applyAndSimulate());
  dom.btnResetDraft.addEventListener("click", () => ctrl.resetDraft());
  dom.btnAddComp.addEventListener("click", () => ctrl.openComponentDrawer(null));
  dom.drawerBackdrop.addEventListener("click", () => ctrl.closeComponentDrawer());
  dom.poolSearch.addEventListener("input", (ev) => {
    state.searchQuery = ev.target.value;
    renderLeftPane(ctrl);
  });
  dom.viewBtns.forEach((b) => {
    b.addEventListener("click", () => {
      state.centerView = b.getAttribute("data-view") || "rts";
      ctrl.render();
    });
  });
  dom.rtabBtns.forEach((b) => {
    b.addEventListener("click", () => {
      state.rightTab = b.getAttribute("data-rtab") || "inspector";
      ctrl.render();
    });
  });
  const onKeyDown = (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      ctrl.applyAndSimulate();
      return;
    }
    const tag = ev.target && ev.target.tagName ? String(ev.target.tagName).toUpperCase() : "";
    if (ev.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT" && !state.drawerDraft) {
      ev.preventDefault();
      state.centerView = "rts";
      state.slashOpen = true;
      state.slashIndex = 0;
      ctrl.render();
      if (dom.slashInput && typeof dom.slashInput.focus === "function") {
        dom.slashInput.focus();
      }
    }
  };
  root.addEventListener("keydown", onKeyDown);

  ctrl.cleanup = () => {
    if (toastTimer) clearTimeout(toastTimer);
    cancelDraftSave();
    root.removeEventListener("keydown", onKeyDown);
    delete parentElement.__basanovaStudio;
  };
  parentElement.__basanovaStudio = ctrl;
  ctrl.render();
  return ctrl.cleanup;
}
