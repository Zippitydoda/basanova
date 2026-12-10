"""Inline HTML5 Canvas 3D/2D player JavaScript for the real-time orbit visualizer."""

from __future__ import annotations

CANVAS_PLAYER_SCRIPT = """(function() {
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
  let pendingIdx = null;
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

  function makeProjector(w, h) {
    const cy = Math.cos(cam.yaw);
    const sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch);
    const sp = Math.sin(cam.pitch);
    const right = [-sy, cy, 0.0];
    const up = [-sp * cy, -sp * sy, cp];
    const toCam = [cp * cy, cp * sy, sp];
    const rView = SCENE.rViewKm || 10000.0;
    const baseScale = (Math.min(w, h) * 0.42 * cam.zoom) / rView;
    const cx = w * 0.5;
    const cyCenter = h * 0.5;
    const camDist = rView * 5.2;

    return {
      cx: cx,
      cy: cyCenter,
      baseScale: baseScale,
      right: right,
      up: up,
      toCam: toCam,
      project: function(pt) {
        const px = pt[0] * right[0] + pt[1] * right[1] + pt[2] * right[2];
        const py = pt[0] * up[0] + pt[1] * up[1] + pt[2] * up[2];
        const pz = pt[0] * toCam[0] + pt[1] * toCam[1] + pt[2] * toCam[2];
        const persp = 1.0 / Math.max(0.35, 1.0 - pz / camDist);
        return {
          x: cx + px * baseScale * persp,
          y: cyCenter - py * baseScale * persp,
          z: pz,
          s: baseScale * persp
        };
      }
    };
  }

  function isBehindEarth(projPt, proj, earthR) {
    if (projPt.z >= 0) return false;
    const dx = projPt.x - proj.cx;
    const dy = projPt.y - proj.cy;
    return (dx * dx + dy * dy) < (earthR * earthR * 0.97);
  }

  function drawShadowCylinder(ctx, proj, reqKm, shadowLen) {
    const steps = 28;
    const ringsFront = [];
    const ringsBack = [];
    for (let i = 0; i <= steps; i++) {
      const th = (i / steps) * Math.PI * 2.0;
      const y = reqKm * Math.cos(th);
      const z = reqKm * Math.sin(th);
      ringsFront.push(proj.project([0.0, y, z]));
      ringsBack.push(proj.project([-shadowLen, y, z]));
    }
    ctx.save();
    ctx.fillStyle = "rgba(49, 46, 129, 0.22)";
    ctx.strokeStyle = "rgba(99, 102, 241, 0.16)";
    ctx.lineWidth = 1;
    for (let i = 0; i < steps; i++) {
      ctx.beginPath();
      ctx.moveTo(ringsFront[i].x, ringsFront[i].y);
      ctx.lineTo(ringsFront[i + 1].x, ringsFront[i + 1].y);
      ctx.lineTo(ringsBack[i + 1].x, ringsBack[i + 1].y);
      ctx.lineTo(ringsBack[i].x, ringsBack[i].y);
      ctx.closePath();
      ctx.fill();
    }
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      if (i === 0) ctx.moveTo(ringsBack[i].x, ringsBack[i].y);
      else ctx.lineTo(ringsBack[i].x, ringsBack[i].y);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawOrbitSegments(ctx, proj, earthR, backHalf) {
    const segments = SCENE.orbitSegments || [];
    ctx.save();
    ctx.lineWidth = backHalf ? 2.0 : 2.8;
    ctx.globalAlpha = backHalf ? 0.35 : 0.95;
    for (let s = 0; s < segments.length; s++) {
      const seg = segments[s];
      const pts = seg.pts;
      if (pts.length < 2) continue;
      ctx.strokeStyle = seg.col;
      ctx.beginPath();
      let penDown = false;
      for (let i = 0; i < pts.length; i++) {
        const p = proj.project(pts[i]);
        const occluded = isBehindEarth(p, proj, earthR);
        const show = backHalf ? occluded : !occluded;
        if (show) {
          if (!penDown) {
            ctx.moveTo(p.x, p.y);
            penDown = true;
          } else {
            ctx.lineTo(p.x, p.y);
          }
        } else {
          penDown = false;
        }
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawEarthGlobe(ctx, proj, reqKm, earthR) {
    const sunSx = proj.right[0];
    const sunSy = -proj.up[0];
    const gradCx = proj.cx + sunSx * earthR * 0.55;
    const gradCy = proj.cy + sunSy * earthR * 0.55;

    ctx.save();
    const grad = ctx.createRadialGradient(
      gradCx,
      gradCy,
      earthR * 0.08,
      proj.cx,
      proj.cy,
      earthR * 1.12
    );
    grad.addColorStop(0.0, "#67c7f5");
    grad.addColorStop(0.38, "#2892d7");
    grad.addColorStop(0.60, "#1d6fa5");
    grad.addColorStop(0.80, "#0d1f42");
    grad.addColorStop(1.0, "#071126");

    ctx.beginPath();
    ctx.arc(proj.cx, proj.cy, earthR, 0, Math.PI * 2.0);
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "rgba(103, 199, 245, 0.38)";
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(proj.cx, proj.cy, earthR, 0, Math.PI * 2.0);
    ctx.clip();

    const rGrid = reqKm * 1.004;
    ctx.strokeStyle = "rgba(226, 232, 240, 0.20)";
    ctx.lineWidth = 1;
    const lats = [-60, -30, 30, 60];
    for (let li = 0; li < lats.length; li++) {
      const latR = (lats[li] * Math.PI) / 180.0;
      const rLat = rGrid * Math.cos(latR);
      const zLat = rGrid * Math.sin(latR);
      ctx.beginPath();
      let pen = false;
      for (let k = 0; k <= 48; k++) {
        const lon = (k / 48) * Math.PI * 2.0;
        const p = proj.project([rLat * Math.cos(lon), rLat * Math.sin(lon), zLat]);
        if (p.z >= 0) {
          if (!pen) { ctx.moveTo(p.x, p.y); pen = true; }
          else ctx.lineTo(p.x, p.y);
        } else {
          pen = false;
        }
      }
      ctx.stroke();
    }

    for (let lonDeg = 0; lonDeg < 360; lonDeg += 45) {
      const lonR = (lonDeg * Math.PI) / 180.0;
      const cl = Math.cos(lonR);
      const sl = Math.sin(lonR);
      ctx.beginPath();
      let pen = false;
      for (let k = 0; k <= 24; k++) {
        const latR = -0.5 * Math.PI + (k / 24) * Math.PI;
        const p = proj.project([rGrid * Math.cos(latR) * cl, rGrid * Math.cos(latR) * sl, rGrid * Math.sin(latR)]);
        if (p.z >= 0) {
          if (!pen) { ctx.moveTo(p.x, p.y); pen = true; }
          else ctx.lineTo(p.x, p.y);
        } else {
          pen = false;
        }
      }
      ctx.stroke();
    }

    ctx.strokeStyle = "rgba(125, 211, 252, 0.55)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let eqPen = false;
    for (let k = 0; k <= 60; k++) {
      const lon = (k / 60) * Math.PI * 2.0;
      const p = proj.project([rGrid * Math.cos(lon), rGrid * Math.sin(lon), 0.0]);
      if (p.z >= 0) {
        if (!eqPen) { ctx.moveTo(p.x, p.y); eqPen = true; }
        else ctx.lineTo(p.x, p.y);
      } else {
        eqPen = false;
      }
    }
    ctx.stroke();

    ctx.strokeStyle = "rgba(251, 191, 36, 0.72)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let termPen = false;
    for (let k = 0; k <= 60; k++) {
      const th = (k / 60) * Math.PI * 2.0;
      const p = proj.project([0.0, rGrid * Math.cos(th), rGrid * Math.sin(th)]);
      if (p.z >= 0) {
        if (!termPen) { ctx.moveTo(p.x, p.y); termPen = true; }
        else ctx.lineTo(p.x, p.y);
      } else {
        termPen = false;
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawSunAndAxes(ctx, proj, rView, reqKm) {
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;
    const axes = [
      [[-rView * 0.9, 0, 0], [rView * 0.9, 0, 0]],
      [[0, -rView * 0.9, 0], [0, rView * 0.9, 0]],
      [[0, 0, -rView * 0.9], [0, 0, rView * 0.9]]
    ];
    for (let i = 0; i < axes.length; i++) {
      const a = proj.project(axes[i][0]);
      const b = proj.project(axes[i][1]);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    const xOuter = rView * 0.96;
    const xInner = reqKm * 1.32;
    const offsets = [
      [0.0, 0.0],
      [0.42 * reqKm, 0.0],
      [-0.42 * reqKm, 0.0],
      [0.0, 0.42 * reqKm],
      [0.0, -0.42 * reqKm]
    ];
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 5]);
    for (let i = 0; i < offsets.length; i++) {
      const p0 = proj.project([xOuter, offsets[i][0], offsets[i][1]]);
      const p1 = proj.project([xInner, offsets[i][0], offsets[i][1]]);
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    const sunLabel = proj.project([xOuter, 0.0, 0.58 * reqKm]);
    ctx.fillStyle = "#fde047";
    ctx.font = "bold 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("SUN (+X)", sunLabel.x, sunLabel.y);
    ctx.restore();
  }

  function drawSurfacePins(ctx, proj) {
    const imgPins = SCENE.imagingPins || [];
    const stPins = SCENE.stationPins || [];
    ctx.save();
    ctx.fillStyle = "#38bdf8";
    for (let i = 0; i < imgPins.length; i++) {
      const p = proj.project(imgPins[i]);
      if (p.z < 0) continue;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y - 5);
      ctx.lineTo(p.x + 5, p.y);
      ctx.lineTo(p.x, p.y + 5);
      ctx.lineTo(p.x - 5, p.y);
      ctx.closePath();
      ctx.fill();
    }
    ctx.fillStyle = "#f87171";
    for (let i = 0; i < stPins.length; i++) {
      const p = proj.project(stPins[i]);
      if (p.z < 0) continue;
      ctx.fillRect(p.x - 4, p.y - 4, 8, 8);
    }
    ctx.restore();
  }

  function drawSpacecraft(ctx, proj, f) {
    if (!f) return;
    const sc = proj.project(f.r);
    const tipPanel = proj.project(f.p);
    const beamEnd = proj.project(f.b);

    ctx.save();
    ctx.strokeStyle = f.bc;
    ctx.lineWidth = f.bt ? 3.2 : 1.8;
    ctx.setLineDash(f.bt ? [] : [4, 4]);
    ctx.beginPath();
    ctx.moveTo(sc.x, sc.y);
    ctx.lineTo(beamEnd.x, beamEnd.y);
    ctx.stroke();
    ctx.setLineDash([]);

    if (f.bt) {
      ctx.fillStyle = f.bc;
      ctx.beginPath();
      ctx.arc(beamEnd.x, beamEnd.y, 4.5, 0, Math.PI * 2.0);
      ctx.fill();
    }

    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(sc.x, sc.y);
    ctx.lineTo(tipPanel.x, tipPanel.y);
    ctx.stroke();

    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.moveTo(tipPanel.x, tipPanel.y - 5);
    ctx.lineTo(tipPanel.x + 5, tipPanel.y);
    ctx.lineTo(tipPanel.x, tipPanel.y + 5);
    ctx.lineTo(tipPanel.x - 5, tipPanel.y);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = f.col;
    ctx.strokeStyle = f.rim;
    ctx.lineWidth = 3.0;
    ctx.beginPath();
    ctx.arc(sc.x, sc.y, 7.5, 0, Math.PI * 2.0);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(f.act.toUpperCase() + "  " + f.soc.toFixed(1) + "%", sc.x + 11, sc.y - 8);
    ctx.restore();
  }

  function draw3d(f) {
    const size = resizeCanvas(canvas3d, ctx3d);
    const w = size.w;
    const h = size.h;
    ctx3d.fillStyle = "#060b19";
    ctx3d.fillRect(0, 0, w, h);

    const reqKm = SCENE.reqKm || 6378.137;
    const rView = SCENE.rViewKm || 10000.0;
    const proj = makeProjector(w, h);
    const earthR = reqKm * proj.baseScale;
    const shadowAfterEarth = proj.toCam[0] < 0;

    drawSunAndAxes(ctx3d, proj, rView, reqKm);
    if (!shadowAfterEarth) {
      drawShadowCylinder(ctx3d, proj, reqKm, rView * 0.98);
    }
    drawOrbitSegments(ctx3d, proj, earthR, true);
    drawEarthGlobe(ctx3d, proj, reqKm, earthR);
    if (shadowAfterEarth) {
      drawShadowCylinder(ctx3d, proj, reqKm, rView * 0.98);
    }
    drawSurfacePins(ctx3d, proj);
    drawOrbitSegments(ctx3d, proj, earthR, false);
    drawSpacecraft(ctx3d, proj, f);
  }

  function draw2d(f) {
    if (!show2d || !f) return;
    const size = resizeCanvas(canvas2d, ctx2d);
    const w = size.w;
    const h = size.h;
    ctx2d.fillStyle = "#0b1220";
    ctx2d.fillRect(0, 0, w, h);

    const reqKm = SCENE.reqKm || 6378.137;
    const rView = SCENE.rViewKm || 10000.0;
    const track = SCENE.track2d || [];

    const padTop = 34;
    const padBot = 34;
    const leftW = Math.floor(w * 0.43);
    const leftBox = {
      x: 46,
      y: padTop,
      w: Math.max(80, leftW - 62),
      h: Math.max(80, h - padTop - padBot)
    };
    const rightX = leftW + 44;
    const rightBox = {
      x: rightX,
      y: padTop,
      w: Math.max(100, w - rightX - 20),
      h: Math.max(80, h - padTop - padBot)
    };

    const lim = Math.max(9000.0, rView * 0.95);
    const scL = Math.min(leftBox.w, leftBox.h) / (2.0 * lim);
    const cxL = leftBox.x + leftBox.w * 0.5;
    const cyL = leftBox.y + leftBox.h * 0.5;

    ctx2d.save();
    ctx2d.fillStyle = "#060b19";
    ctx2d.fillRect(leftBox.x, leftBox.y, leftBox.w, leftBox.h);
    ctx2d.beginPath();
    ctx2d.rect(leftBox.x, leftBox.y, leftBox.w, leftBox.h);
    ctx2d.clip();

    ctx2d.fillStyle = "rgba(148, 163, 184, 0.14)";
    ctx2d.fillRect(leftBox.x, cyL - reqKm * scL, leftBox.w * 0.5, reqKm * scL * 2.0);

    ctx2d.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    ctx2d.moveTo(leftBox.x, cyL);
    ctx2d.lineTo(leftBox.x + leftBox.w, cyL);
    ctx2d.moveTo(cxL, leftBox.y);
    ctx2d.lineTo(cxL, leftBox.y + leftBox.h);
    ctx2d.stroke();

    ctx2d.beginPath();
    ctx2d.arc(cxL, cyL, reqKm * scL, 0, Math.PI * 2.0);
    ctx2d.fillStyle = "rgba(56, 189, 248, 0.24)";
    ctx2d.fill();
    ctx2d.strokeStyle = "#38bdf8";
    ctx2d.lineWidth = 1.6;
    ctx2d.stroke();

    for (let i = 0; i < track.length; i++) {
      ctx2d.fillStyle = track[i][4];
      ctx2d.fillRect(cxL + track[i][0] * scL - 1.5, cyL - track[i][1] * scL - 1.5, 3, 3);
    }

    ctx2d.fillStyle = "#facc15";
    ctx2d.strokeStyle = "#060b19";
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    ctx2d.arc(cxL + f.r[0] * scL, cyL - f.r[1] * scL, 5.5, 0, Math.PI * 2.0);
    ctx2d.fill();
    ctx2d.stroke();
    ctx2d.restore();

    ctx2d.strokeStyle = "#334155";
    ctx2d.strokeRect(leftBox.x, leftBox.y, leftBox.w, leftBox.h);
    ctx2d.fillStyle = "#e2e8f0";
    ctx2d.font = "600 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx2d.textAlign = "center";
    ctx2d.fillText("Ecliptic Projection (Sun +X, Shadow -X)", leftBox.x + leftBox.w * 0.5, 21);
    ctx2d.fillStyle = "#94a3b8";
    ctx2d.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx2d.fillText("X — Toward Sun (km)", leftBox.x + leftBox.w * 0.5, h - 10);

    ctx2d.save();
    ctx2d.fillStyle = "#060b19";
    ctx2d.fillRect(rightBox.x, rightBox.y, rightBox.w, rightBox.h);
    ctx2d.beginPath();
    ctx2d.rect(rightBox.x, rightBox.y, rightBox.w, rightBox.h);
    ctx2d.clip();

    function mapLon(lon) { return rightBox.x + ((lon + 185.0) / 370.0) * rightBox.w; }
    function mapLat(lat) { return rightBox.y + ((95.0 - lat) / 190.0) * rightBox.h; }

    ctx2d.fillStyle = "rgba(148, 163, 184, 0.14)";
    ctx2d.fillRect(mapLon(-180), rightBox.y, mapLon(-90) - mapLon(-180), rightBox.h);
    ctx2d.fillRect(mapLon(90), rightBox.y, mapLon(180) - mapLon(90), rightBox.h);

    ctx2d.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx2d.lineWidth = 1;
    const lonTicks = [-180, -90, 0, 90, 180];
    for (let i = 0; i < lonTicks.length; i++) {
      const gx = mapLon(lonTicks[i]);
      ctx2d.beginPath();
      ctx2d.moveTo(gx, rightBox.y);
      ctx2d.lineTo(gx, rightBox.y + rightBox.h);
      ctx2d.stroke();
    }
    const latTicks = [-60, -30, 0, 30, 60];
    for (let i = 0; i < latTicks.length; i++) {
      const gy = mapLat(latTicks[i]);
      ctx2d.beginPath();
      ctx2d.moveTo(rightBox.x, gy);
      ctx2d.lineTo(rightBox.x + rightBox.w, gy);
      ctx2d.stroke();
    }

    for (let i = 0; i < track.length; i++) {
      ctx2d.fillStyle = track[i][4];
      ctx2d.fillRect(mapLon(track[i][2]) - 1.5, mapLat(track[i][3]) - 1.5, 3, 3);
    }

    ctx2d.fillStyle = "#facc15";
    ctx2d.strokeStyle = "#060b19";
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    ctx2d.arc(mapLon(f.lon), mapLat(f.lat), 5.5, 0, Math.PI * 2.0);
    ctx2d.fill();
    ctx2d.stroke();
    ctx2d.restore();

    ctx2d.strokeStyle = "#334155";
    ctx2d.strokeRect(rightBox.x, rightBox.y, rightBox.w, rightBox.h);
    ctx2d.fillStyle = "#e2e8f0";
    ctx2d.font = "600 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx2d.textAlign = "center";
    ctx2d.fillText("Sub-Satellite Ground Track (Inertial Lon vs. Lat)", rightBox.x + rightBox.w * 0.5, 21);
    ctx2d.fillStyle = "#94a3b8";
    ctx2d.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    for (let i = 0; i < lonTicks.length; i++) {
      ctx2d.fillText(lonTicks[i] + "°", mapLon(lonTicks[i]), rightBox.y + rightBox.h + 13);
    }
    ctx2d.fillText("Subsolar Longitude (°) — 0° = Noon, ±180° = Midnight", rightBox.x + rightBox.w * 0.5, h - 6);
    ctx2d.textAlign = "right";
    for (let i = 0; i < latTicks.length; i++) {
      ctx2d.fillText(latTicks[i] + "°", rightBox.x - 6, mapLat(latTicks[i]) + 4);
    }
  }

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

    const sampled = sampleFrameAtTime(simTimeMin);
    if (sampled) {
      applySample(sampled.sample, sampled.idx);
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
      applySample(paused ? paused.sample : FRAMES[currentIdx], currentIdx);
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
    pendingIdx = idx;
    if (pendingIdx !== null) {
      const target = pendingIdx;
      pendingIdx = null;
      applyFrame(target);
    }
  });

  window.addEventListener("resize", redrawCurrent);

  buildLegend();
  applyFrame(0);
})();"""
