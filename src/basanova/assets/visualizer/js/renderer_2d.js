  // Part 3 of 4 in the visualizer IIFE bundle (depends on state_and_hud.js globals:
  // SCENE, show2d, canvas2d, ctx2d, resizeCanvas, activeOrbitForFrame). Exports draw2d().
  // Left panel: ecliptic X-Y projection (-X shadow band).
  // Right panel: inertial subsolar lon/lat ground track (night bands beyond ±90°).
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
    const activeOrb = activeOrbitForFrame(f);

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
      const pt = track[i];
      if (pt.orb !== undefined && pt.orb !== activeOrb) continue;
      ctx2d.fillStyle = pt.col;
      ctx2d.fillRect(cxL + pt.x * scL - 1.5, cyL - pt.y * scL - 1.5, 3, 3);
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
      const pt = track[i];
      if (pt.orb !== undefined && pt.orb !== activeOrb) continue;
      ctx2d.fillStyle = pt.col;
      ctx2d.fillRect(mapLon(pt.lon) - 1.5, mapLat(pt.lat) - 1.5, 3, 3);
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
