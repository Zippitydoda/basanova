  // Part 1 of 4 in the single-IIFE visualizer bundle (_visualizer_template.py concatenates:
  // state_and_hud.js -> renderer_3d.js -> renderer_2d.js -> controls.js).
  // Defines shared SCENE/FRAMES/META payloads, DOM handles, camera/playback state,
  // DPR-aware canvas resizing, HUD updates, and linear frame interpolation.
  const SCENE = __SCENE_JSON__;
  const FRAMES = __FRAMES_JSON__;
  const META = __META_JSON__;

  const canvas3d = document.getElementById("canvas3d");
  const canvas2d = document.getElementById("canvas2d");
  const ctx3d = canvas3d.getContext("2d");
  const ctx2d = canvas2d.getContext("2d");
  const legend3d = document.getElementById("legend3d");
  const wrap2d = document.getElementById("wrap2d");

  const btnPlay = document.getElementById("btnPlay");
  const btnReset = document.getElementById("btnReset");
  const btnToggle2d = document.getElementById("btnToggle2d");
  const btnZoomIn = document.getElementById("btnZoomIn");
  const btnZoomOut = document.getElementById("btnZoomOut");
  const btnResetView = document.getElementById("btnResetView");
  const selSpeed = document.getElementById("selSpeed");
  const scrubber = document.getElementById("scrubber");
  const timeCounter = document.getElementById("timeCounter");

  const hudTime = document.getElementById("hudTime");
  const hudOrb = document.getElementById("hudOrb");
  const hudEcl = document.getElementById("hudEcl");
  const hudAct = document.getElementById("hudAct");
  const hudActSub = document.getElementById("hudActSub");
  const hudTilt = document.getElementById("hudTilt");
  const hudCos = document.getElementById("hudCos");
  const hudPower = document.getElementById("hudPower");
  const hudNet = document.getElementById("hudNet");
  const hudSoc = document.getElementById("hudSoc");
  const hudWh = document.getElementById("hudWh");

  scrubber.max = String(Math.max(0, FRAMES.length - 1));

  const DEFAULT_CAM = { yaw: -0.93, pitch: 0.46, zoom: 1.0 };
  const cam = { yaw: DEFAULT_CAM.yaw, pitch: DEFAULT_CAM.pitch, zoom: DEFAULT_CAM.zoom };

  let currentIdx = 0;
  let simTimeMin = FRAMES.length > 0 ? FRAMES[0].t : 0.0;
  let playing = false;
  let show2d = true;
  let lastTs = null;
  let rafId = null;
  let currentSample = FRAMES.length > 0 ? FRAMES[0] : null;
  let dragState = null;

  function buildLegend() {
    while (legend3d.firstChild) {
      legend3d.removeChild(legend3d.firstChild);
    }
    const items = SCENE.legend || [];
    if (items.length === 0) {
      legend3d.style.display = "none";
      return;
    }
    legend3d.style.display = "flex";
    for (let i = 0; i < items.length; i++) {
      const row = document.createElement("div");
      row.className = "legend-item";
      const swatch = document.createElement("span");
      swatch.className = "legend-swatch";
      swatch.style.backgroundColor = items[i][1];
      const label = document.createElement("span");
      label.textContent = items[i][0];
      row.appendChild(swatch);
      row.appendChild(label);
      legend3d.appendChild(row);
    }
  }

  function resizeCanvas(canvas, ctx) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.round(rect.width));
    const h = Math.max(100, Math.round(rect.height));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const bw = Math.round(w * dpr);
    const bh = Math.round(h * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w: w, h: h };
  }

  // Use textContent exclusively so spacecraft/activity labels cannot inject HTML or script nodes.
  function updateHud(f) {
    if (!f) return;
    timeCounter.textContent = "t = " + f.t.toFixed(1) + " / " + META.maxTimeMin.toFixed(1) + " min";
    hudTime.textContent = f.t.toFixed(1) + " min";
    hudOrb.textContent = "Orbit #" + f.orb.toFixed(2);
    hudEcl.textContent = f.ecl ? "ECLIPSE" : "SUNLIGHT";
    hudEcl.style.color = f.ecl ? "#94a3b8" : "#fde047";
    hudAct.textContent = f.act.toUpperCase();
    hudAct.style.color = f.dead ? "#f87171" : f.col;
    hudActSub.textContent = f.dead ? "Survival Limit Breached!" : "Active Mode";
    hudTilt.textContent = f.tilt.toFixed(1) + "°";
    hudCos.textContent = "cos = " + f.cos.toFixed(2);
    hudPower.textContent = "+" + f.sol.toFixed(0) + "W / -" + f.load.toFixed(0) + "W";
    const net = f.sol - f.load;
    hudNet.textContent = "Net " + (net >= 0 ? "+" : "") + net.toFixed(0) + " W";
    hudSoc.textContent = f.soc.toFixed(2) + "%";
    hudSoc.style.color = f.soc < META.minSocLimit ? "#f87171" : "#4ade80";
    hudWh.textContent = f.wh.toFixed(1) + " Wh";
  }

  function activeOrbitForFrame(f) {
    if (!f) return 1;
    const maxOrb = META.maxOrbit || 1;
    return Math.max(1, Math.min(maxOrb, Math.floor(f.orb + 1e-6)));
  }

  function lerp(a, b, alpha) {
    return a + (b - a) * alpha;
  }

  function lerpVec3(v0, v1, alpha) {
    return [lerp(v0[0], v1[0], alpha), lerp(v0[1], v1[1], alpha), lerp(v0[2], v1[2], alpha)];
  }

  function findIndexForTime(targetMin) {
    let lo = 0;
    let hi = FRAMES.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (FRAMES[mid].t < targetMin) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  // Binary-search FRAMES by time, linearly interpolate continuous vectors/SoC,
  // snap discrete modes at alpha = 0.5, and avoid interpolating across ±180° longitude wraps.
  function sampleFrameAtTime(targetMin) {
    if (FRAMES.length === 0) return null;
    const hiIdx = findIndexForTime(targetMin);
    const loIdx = Math.max(0, hiIdx - 1);
    const f0 = FRAMES[loIdx];
    const f1 = FRAMES[hiIdx];
    const span = f1.t - f0.t;
    const alpha = span > 1e-6 ? Math.max(0.0, Math.min(1.0, (targetMin - f0.t) / span)) : 0.0;
    const base = alpha >= 0.5 ? f1 : f0;
    const sameBeam = f0.bt === f1.bt;
    const wrapLon = Math.abs(f1.lon - f0.lon) >= 180.0;

    return {
      idx: alpha >= 0.5 ? hiIdx : loIdx,
      sample: {
        t: lerp(f0.t, f1.t, alpha),
        orb: lerp(f0.orb, f1.orb, alpha),
        ecl: base.ecl,
        dead: base.dead,
        act: base.act,
        col: base.col,
        rim: base.rim,
        tilt: base.tilt,
        cos: base.cos,
        sol: base.sol,
        load: base.load,
        soc: lerp(f0.soc, f1.soc, alpha),
        wh: lerp(f0.wh, f1.wh, alpha),
        r: lerpVec3(f0.r, f1.r, alpha),
        p: lerpVec3(f0.p, f1.p, alpha),
        b: sameBeam ? lerpVec3(f0.b, f1.b, alpha) : base.b,
        bt: base.bt,
        bc: base.bc,
        lon: wrapLon ? base.lon : lerp(f0.lon, f1.lon, alpha),
        lat: lerp(f0.lat, f1.lat, alpha)
      }
    };
  }
