"""Self-contained HTML/CSS/JS template for the real-time 3D/2D orbit visualizer."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RealtimeHtmlContext:
    """Serialized payloads inserted into the real-time visualizer HTML template."""

    escaped_title: str
    plotly_script_tag: str
    fig3d_json: str
    fig2d_json: str
    frames_json: str
    meta_json: str


REALTIME_PLAYER_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__ — 3D Orbit &amp; Attitude Visualizer</title>
__PLOTLY_SCRIPT__
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    background: #060b19;
    color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .viz-shell {
    background: #060b19;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 12px;
  }
  .cockpit-main {
    display: grid;
    grid-template-columns: minmax(0, 1.85fr) minmax(240px, 1fr);
    gap: 12px;
    align-items: stretch;
    margin-bottom: 12px;
  }
  .stage-col {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
  }
  .hud-col {
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 9px 12px;
  }
  button.ctrl-btn {
    border: 1px solid #38bdf8;
    background: #0284c7;
    color: #ffffff;
    font-size: 13px;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 7px;
    cursor: pointer;
    white-space: nowrap;
  }
  button.ctrl-btn.secondary {
    border-color: #475569;
    background: #1e293b;
    color: #e2e8f0;
  }
  button.ctrl-btn:hover { filter: brightness(1.1); }
  select.ctrl-select {
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 7px;
    padding: 6px 9px;
    font-size: 13px;
  }
  input.scrubber {
    flex: 1 1 180px;
    accent-color: #38bdf8;
    cursor: pointer;
    height: 8px;
    min-width: 100px;
  }
  .time-readout {
    font-family: Consolas, monospace;
    font-size: 13px;
    color: #cbd5e1;
    white-space: nowrap;
  }
  .hud-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 8px;
    height: 100%;
  }
  .hud-card {
    background: #0f172a;
    border: 1px solid #334155;
    border-left: 3px solid #38bdf8;
    border-radius: 9px;
    padding: 9px 12px;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .hud-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 3px;
  }
  .hud-val {
    font-size: 17px;
    font-weight: 700;
    color: #f8fafc;
    font-family: Consolas, monospace;
  }
  .hud-sub {
    font-size: 12px;
    color: #cbd5e1;
    margin-top: 2px;
  }
  .plot-wrap {
    border: 1px solid #1e293b;
    border-radius: 10px;
    overflow: hidden;
    background: #060b19;
  }
  .plot-wrap.stage-3d {
    flex: 1 1 auto;
  }
  .plot-wrap.map-2d {
    background: #0b1220;
  }
  @media (max-width: 960px) {
    .cockpit-main {
      grid-template-columns: 1fr;
    }
    .hud-grid {
      grid-template-columns: repeat(3, minmax(120px, 1fr));
      height: auto;
    }
  }
  @media (max-width: 600px) {
    .hud-grid {
      grid-template-columns: repeat(2, minmax(120px, 1fr));
    }
  }
</style>
</head>
<body>
<div class="viz-shell">
  <div class="cockpit-main">
    <div class="stage-col">
      <div class="plot-wrap stage-3d"><div id="plot3d"></div></div>
      <div class="controls">
        <button id="btnPlay" class="ctrl-btn" type="button">Play</button>
        <button id="btnReset" class="ctrl-btn secondary" type="button">Reset</button>
        <select id="selSpeed" class="ctrl-select" aria-label="Playback Speed">
          <option value="3">3 min/s</option>
          <option value="6" selected>6 min/s</option>
          <option value="15">15 min/s</option>
          <option value="30">30 min/s</option>
        </select>
        <input id="scrubber" class="scrubber" type="range" min="0" max="0" step="1" value="0" aria-label="Simulation timeline" />
        <span id="timeCounter" class="time-readout">t = 0.0 / 0.0 min</span>
        <button id="btnToggle2d" class="ctrl-btn secondary" type="button" aria-expanded="true">Hide 2D map</button>
      </div>
    </div>

    <div class="hud-col">
      <div class="hud-grid">
        <div class="hud-card">
          <div class="hud-label">Time / Orbit</div>
          <div id="hudTime" class="hud-val">-</div>
          <div id="hudOrb" class="hud-sub">-</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Illumination</div>
          <div id="hudEcl" class="hud-val">-</div>
          <div id="hudEclSub" class="hud-sub">Earth Shadow Check</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Activity</div>
          <div id="hudAct" class="hud-val">-</div>
          <div id="hudActSub" class="hud-sub">Active Mode</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Array Sun-Tilt</div>
          <div id="hudTilt" class="hud-val">-</div>
          <div id="hudCos" class="hud-sub">-</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Power Balance</div>
          <div id="hudPower" class="hud-val">-</div>
          <div id="hudNet" class="hud-sub">-</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Battery SoC</div>
          <div id="hudSoc" class="hud-val">-</div>
          <div id="hudWh" class="hud-sub">-</div>
        </div>
      </div>
    </div>
  </div>

  <div id="wrap2d" class="plot-wrap map-2d"><div id="plot2d"></div></div>
</div>

<script>
(function() {
  const FIG3D = __FIG3D_JSON__;
  const FIG2D = __FIG2D_JSON__;
  const FRAMES = __FRAMES_JSON__;
  const META = __META_JSON__;

  const btnPlay = document.getElementById("btnPlay");
  const btnReset = document.getElementById("btnReset");
  const btnToggle2d = document.getElementById("btnToggle2d");
  const wrap2d = document.getElementById("wrap2d");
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

  let currentIdx = 0;
  let simTimeMin = FRAMES.length > 0 ? FRAMES[0].t : 0.0;
  let playing = false;
  let show2d = true;
  let lastTs = null;
  let last2dTs = -1e9;
  let lastStyleKey = "";
  let inFlight = false;
  let pendingIdx = null;
  let rafId = null;

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function updateHud(f) {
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

  function applySample(f, idx, force2d, nowTs) {
    if (!f) return Promise.resolve();
    currentIdx = idx;
    scrubber.value = String(idx);
    updateHud(f);

    const iMarker = META.dyn3d[0];
    const iBeam = META.dyn3d[2];
    const styleKey = f.act + "|" + f.dead + "|" + f.ecl + "|" + f.bt + "|" + f.bc;

    const jobs = [
      Plotly.restyle("plot3d", {
        x: [[f.r[0]], [f.r[0], f.p[0]], [f.r[0], f.b[0]]],
        y: [[f.r[1]], [f.r[1], f.p[1]], [f.r[1], f.b[1]]],
        z: [[f.r[2]], [f.r[2], f.p[2]], [f.r[2], f.b[2]]]
      }, META.dyn3d)
    ];

    if (styleKey !== lastStyleKey) {
      lastStyleKey = styleKey;
      jobs.push(
        Plotly.restyle("plot3d", {
          text: [["<b>  " + escapeHtml(f.act.toUpperCase()) + "</b>"]],
          "marker.color": [f.col],
          "marker.line.color": [f.rim]
        }, [iMarker]),
        Plotly.restyle("plot3d", {
          mode: [f.bt ? "lines+markers" : "lines"],
          "line.color": [f.bc],
          "line.width": [f.bt ? 6 : 3],
          "line.dash": [f.bt ? "solid" : "dot"],
          "marker.color": [f.bc]
        }, [iBeam])
      );
    }

    const tsNow = typeof nowTs === "number" ? nowTs : performance.now();
    if (show2d && (force2d || (tsNow - last2dTs >= 90.0))) {
      last2dTs = tsNow;
      jobs.push(
        Plotly.restyle("plot2d", {
          x: [[f.r[0]], [f.lon]],
          y: [[f.r[1]], [f.lat]]
        }, META.dyn2d)
      );
    }

    return Promise.all(jobs);
  }

  function applyFrame(idx, force2d) {
    if (FRAMES.length === 0) return Promise.resolve();
    const clamped = Math.max(0, Math.min(FRAMES.length - 1, idx));
    return applySample(FRAMES[clamped], clamped, force2d !== false, performance.now());
  }

  function loop(ts) {
    if (!playing) return;
    if (lastTs === null) lastTs = ts;
    const dtSec = Math.min(0.25, Math.max(0.0, (ts - lastTs) / 1000.0));
    lastTs = ts;

    const speed = parseFloat(selSpeed.value) || 6.0;
    simTimeMin += dtSec * speed;
    if (simTimeMin > META.maxTimeMin) {
      simTimeMin = 0.0;
    }

    if (!inFlight) {
      const sampled = sampleFrameAtTime(simTimeMin);
      if (sampled) {
        inFlight = true;
        applySample(sampled.sample, sampled.idx, false, ts).finally(function() {
          inFlight = false;
        });
      }
    }
    rafId = window.requestAnimationFrame(loop);
  }

  function setPlaying(state) {
    playing = state;
    btnPlay.textContent = playing ? "Pause" : "Play";
    lastTs = null;
    if (playing) {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(loop);
    } else if (rafId !== null) {
      window.cancelAnimationFrame(rafId);
      rafId = null;
      const paused = sampleFrameAtTime(simTimeMin);
      const fallback = FRAMES[currentIdx];
      applySample(paused ? paused.sample : fallback, currentIdx, true, performance.now());
    }
  }

  btnPlay.addEventListener("click", function() {
    setPlaying(!playing);
  });

  btnReset.addEventListener("click", function() {
    setPlaying(false);
    simTimeMin = 0.0;
    applyFrame(0, true);
  });

  btnToggle2d.addEventListener("click", function() {
    show2d = !show2d;
    wrap2d.style.display = show2d ? "block" : "none";
    btnToggle2d.textContent = show2d ? "Hide 2D map" : "Show 2D map";
    btnToggle2d.setAttribute("aria-expanded", show2d ? "true" : "false");
    if (show2d) {
      Plotly.Plots.resize("plot2d");
      applyFrame(currentIdx, true);
    }
  });

  function flushPendingScrub() {
    if (pendingIdx === null || inFlight) return;
    const nextIdx = pendingIdx;
    pendingIdx = null;
    inFlight = true;
    applyFrame(nextIdx, true).finally(function() {
      inFlight = false;
      flushPendingScrub();
    });
  }

  scrubber.addEventListener("input", function() {
    setPlaying(false);
    const idx = parseInt(scrubber.value, 10) || 0;
    if (FRAMES[idx]) simTimeMin = FRAMES[idx].t;
    pendingIdx = idx;
    flushPendingScrub();
  });

  const plotConfig = { responsive: true, displaylogo: false };
  if (typeof Plotly === "undefined") {
    timeCounter.textContent = "Error: Plotly library failed to load.";
    return;
  }
  Promise.all([
    Plotly.newPlot("plot3d", FIG3D.data, FIG3D.layout, plotConfig),
    Plotly.newPlot("plot2d", FIG2D.data, FIG2D.layout, plotConfig)
  ]).then(function() {
    applyFrame(0, true);
  }).catch(function(err) {
    timeCounter.textContent = "Visualizer error: " + (err && err.message ? err.message : String(err));
  });
})();
</script>
</body>
</html>
"""

_PLACEHOLDER_RE = re.compile(
    r"__(?:TITLE|PLOTLY_SCRIPT|FIG3D_JSON|FIG2D_JSON|FRAMES_JSON|META_JSON)__"
)


def render_realtime_html(ctx: RealtimeHtmlContext) -> str:
    """Substitute serialized figure and frame JSON payloads in a single pass."""
    replacements = {
        "__TITLE__": ctx.escaped_title,
        "__PLOTLY_SCRIPT__": ctx.plotly_script_tag,
        "__FIG3D_JSON__": ctx.fig3d_json,
        "__FIG2D_JSON__": ctx.fig2d_json,
        "__FRAMES_JSON__": ctx.frames_json,
        "__META_JSON__": ctx.meta_json,
    }
    return _PLACEHOLDER_RE.sub(lambda match: replacements[match.group(0)], REALTIME_PLAYER_TEMPLATE)
