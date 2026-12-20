  // Part 2 of 4 in the visualizer IIFE bundle (depends on state_and_hud.js globals:
  // SCENE, cam, canvas3d, ctx3d, resizeCanvas, activeOrbitForFrame). Exports draw3d().
  //
  // Build a weak-perspective camera basis in Earth-centered inertial coords (+X toward Sun).
  // Right-handed screen axes: right (+x), up (+y), toCam (+z toward viewer).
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

  // Split orbit polylines into back-half (occluded behind Earth disc) and front-half passes
  // using a slightly shrunk disc radius (0.97) to prevent edge flicker along the limb.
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

  function drawOrbitSegments(ctx, proj, earthR, backHalf, activeOrb) {
    const segments = SCENE.orbitSegments || [];
    ctx.save();
    ctx.lineWidth = backHalf ? 2.0 : 2.8;
    ctx.globalAlpha = backHalf ? 0.35 : 0.95;
    for (let s = 0; s < segments.length; s++) {
      const seg = segments[s];
      if (seg.orb !== undefined && seg.orb !== activeOrb) continue;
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
    // Painter's-algorithm depth order: when the camera faces the sunlit side (toCam[0] >= 0),
    // the -X shadow cylinder lies behind Earth; from the night side (toCam[0] < 0), draw it on top.
    const shadowAfterEarth = proj.toCam[0] < 0;
    const activeOrb = activeOrbitForFrame(f);

    drawSunAndAxes(ctx3d, proj, rView, reqKm);
    if (!shadowAfterEarth) {
      drawShadowCylinder(ctx3d, proj, reqKm, rView * 0.98);
    }
    drawOrbitSegments(ctx3d, proj, earthR, true, activeOrb);
    drawEarthGlobe(ctx3d, proj, reqKm, earthR);
    if (shadowAfterEarth) {
      drawShadowCylinder(ctx3d, proj, reqKm, rView * 0.98);
    }
    drawSurfacePins(ctx3d, proj);
    drawOrbitSegments(ctx3d, proj, earthR, false, activeOrb);
    drawSpacecraft(ctx3d, proj, f);
  }
