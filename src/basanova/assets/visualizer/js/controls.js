  // Part 4 of 4 in the visualizer IIFE bundle (depends on state_and_hud.js, renderer_3d.js,
  // and renderer_2d.js). Wires playback loop, scrubber, 2D map toggle, drag rotation,
  // and Ctrl/Cmd+wheel zoom, then initializes the legend and frame 0.
  function applySample(f, idx) {
    if (!f) return;
    currentIdx = idx;
    currentSample = f;
    scrubber.value = String(idx);
    updateHud(f);
    draw3d(f);
    draw2d(f);
  }

  function applyFrame(idx) {
    if (FRAMES.length === 0) return;
    const clamped = Math.max(0, Math.min(FRAMES.length - 1, idx));
    applySample(FRAMES[clamped], clamped);
  }

  function redrawCurrent() {
    if (currentSample) {
      draw3d(currentSample);
      draw2d(currentSample);
    }
  }

  function stopPlayback() {
    playing = false;
    btnPlay.textContent = "Play";
    lastTs = null;
    if (rafId !== null) {
      window.cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function loop(ts) {
    if (!playing) return;
    if (lastTs === null) lastTs = ts;
    const dtSec = Math.min(0.25, Math.max(0.0, (ts - lastTs) / 1000.0));
    lastTs = ts;

    const speed = parseFloat(selSpeed.value) || 6.0;
    simTimeMin += dtSec * speed;
    // Clamp and stop cleanly on the final simulation frame (no automatic loop).
    if (simTimeMin >= META.maxTimeMin) {
      simTimeMin = META.maxTimeMin;
      stopPlayback();
      applyFrame(FRAMES.length - 1);
      return;
    }

    const sampled = sampleFrameAtTime(simTimeMin);
    if (sampled) {
      applySample(sampled.sample, sampled.idx);
    }
    rafId = window.requestAnimationFrame(loop);
  }

  function setPlaying(state) {
    if (state) {
      playing = true;
      btnPlay.textContent = "Pause";
      lastTs = null;
      // Clicking Play while stopped at the end restarts playback from t = 0.
      if (simTimeMin >= META.maxTimeMin - 1e-6) {
        simTimeMin = 0.0;
        applyFrame(0);
      }
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(loop);
    } else {
      const wasRunning = rafId !== null;
      stopPlayback();
      if (wasRunning) {
        const paused = sampleFrameAtTime(simTimeMin);
        applySample(paused ? paused.sample : FRAMES[currentIdx], currentIdx);
      }
    }
  }

  btnPlay.addEventListener("click", function() {
    setPlaying(!playing);
  });

  btnReset.addEventListener("click", function() {
    setPlaying(false);
    simTimeMin = 0.0;
    applyFrame(0);
  });

  btnToggle2d.addEventListener("click", function() {
    show2d = !show2d;
    wrap2d.style.display = show2d ? "block" : "none";
    btnToggle2d.textContent = show2d ? "Hide 2D map" : "Show 2D map";
    btnToggle2d.setAttribute("aria-expanded", show2d ? "true" : "false");
    if (show2d) {
      draw2d(currentSample || FRAMES[currentIdx]);
    }
  });

  btnZoomIn.addEventListener("click", function() {
    cam.zoom = Math.min(3.2, cam.zoom * 1.18);
    redrawCurrent();
  });

  btnZoomOut.addEventListener("click", function() {
    cam.zoom = Math.max(0.55, cam.zoom / 1.18);
    redrawCurrent();
  });

  btnResetView.addEventListener("click", function() {
    cam.yaw = DEFAULT_CAM.yaw;
    cam.pitch = DEFAULT_CAM.pitch;
    cam.zoom = DEFAULT_CAM.zoom;
    redrawCurrent();
  });

  canvas3d.addEventListener("pointerdown", function(e) {
    dragState = { x: e.clientX, y: e.clientY, yaw: cam.yaw, pitch: cam.pitch };
    canvas3d.classList.add("dragging");
    if (canvas3d.setPointerCapture) {
      canvas3d.setPointerCapture(e.pointerId);
    }
  });

  canvas3d.addEventListener("pointermove", function(e) {
    if (!dragState) return;
    const dx = e.clientX - dragState.x;
    const dy = e.clientY - dragState.y;
    cam.yaw = dragState.yaw - dx * 0.008;
    cam.pitch = Math.max(-1.48, Math.min(1.48, dragState.pitch + dy * 0.008));
    redrawCurrent();
  });

  function endDrag() {
    dragState = null;
    canvas3d.classList.remove("dragging");
  }
  canvas3d.addEventListener("pointerup", endDrag);
  canvas3d.addEventListener("pointercancel", endDrag);

  canvas3d.addEventListener("wheel", function(e) {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.1 : 0.9;
    cam.zoom = Math.max(0.55, Math.min(3.2, cam.zoom * factor));
    redrawCurrent();
  }, { passive: false });

  scrubber.addEventListener("input", function() {
    setPlaying(false);
    const idx = parseInt(scrubber.value, 10) || 0;
    if (FRAMES[idx]) simTimeMin = FRAMES[idx].t;
    applyFrame(idx);
  });

  window.addEventListener("resize", redrawCurrent);

  buildLegend();
  applyFrame(0);
