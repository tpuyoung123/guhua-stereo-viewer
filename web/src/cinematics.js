/** Camera choreography presets used by the viewer's cinematic controls. */

function smoothstep(t) {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

export const CINEMATIC_PRESETS = {
  scroll_intro: {
    name: "长卷漫游",
    duration: 15.0,
    update(t, engine) {
      const layout = engine.manifest?.layout || "standard";
      const bounds = engine.getPanBounds(1.15);
      engine.setExplode(0);

      if (t < 2.4) {
        const p = smoothstep(t / 2.4);
        engine.setReliefProgress(p);
        const startPanX = layout === "wide-scroll" ? -bounds.maxX * 0.78 : 0;
        const startPanY = layout === "tall-scroll" ? -bounds.maxY * 0.75 : 0;
        engine.setCameraTarget({
          yaw: lerp(-0.06, 0.03, p),
          pitch: 0.02,
          zoom: lerp(0.98, 1.16, p),
          panX: startPanX,
          panY: startPanY,
        });
        return;
      }

      const p = smoothstep((t - 2.4) / 12.6);
      engine.setReliefProgress(1.0);
      if (layout === "wide-scroll") {
        engine.setCameraTarget({
          yaw: Math.sin(p * Math.PI * 2.0) * 0.13,
          pitch: 0.02 * Math.sin(p * Math.PI * 2.0),
          zoom: 1.16 + 0.16 * Math.sin(p * Math.PI),
          panX: lerp(-bounds.maxX * 0.78, bounds.maxX * 0.82, p),
          panY: 0,
        });
      } else if (layout === "tall-scroll") {
        engine.setCameraTarget({
          yaw: Math.sin(p * Math.PI * 2.0) * 0.14,
          pitch: lerp(-0.035, 0.045, p),
          zoom: 1.16 + 0.16 * Math.sin(p * Math.PI),
          panX: 0,
          panY: lerp(-bounds.maxY * 0.78, bounds.maxY * 0.76, p),
        });
      } else {
        engine.setCameraTarget({
          yaw: Math.sin(p * Math.PI * 2.0) * 0.18,
          pitch: Math.sin(p * Math.PI) * 0.05,
          zoom: 1.14 + 0.2 * Math.sin(p * Math.PI),
          panX: Math.sin(p * Math.PI) * 0.1,
          panY: 0,
        });
      }
    },
  },

  wide_parallax: {
    name: "大角度视差",
    duration: 11.0,
    update(t, engine) {
      const p = t / 11.0;
      engine.setReliefProgress(1.0);
      engine.setExplode(0);
      const yaw = Math.sin(p * Math.PI * 2.0) * 0.22;
      const pitch = Math.sin(p * Math.PI * 4.0) * 0.045;
      const zoom = 1.2 + 0.16 * Math.sin(p * Math.PI);
      engine.setCameraTarget({
        yaw,
        pitch,
        zoom,
        panX: engine.camHome.panX - Math.sin(p * Math.PI * 2.0) * 0.12,
        panY: engine.camHome.panY,
      });
    },
  },

  explode_growth: {
    name: "分层显影",
    duration: 13.0,
    update(t, engine) {
      engine.setReliefProgress(1.0);
      const px = engine.camHome.panX;
      const py = engine.camHome.panY;

      if (t < 3.0) {
        const p = smoothstep(t / 3.0);
        engine.setCameraTarget({
          yaw: lerp(0.0, 0.22, p),
          pitch: lerp(0.0, 0.06, p),
          zoom: lerp(1.1, 1.0, p),
          panX: px,
          panY: py,
        });
        engine.setExplode(lerp(0.0, 0.30, p));
      } else if (t < 4.5) {
        engine.setExplode(0.30);
        engine.setCameraTarget({ yaw: 0.22, pitch: 0.06, zoom: 1.0, panX: px, panY: py });
      } else if (t < 9.0) {
        const p = smoothstep((t - 4.5) / 4.5);
        engine.setExplode(0.30);
        engine.setCameraTarget({
          yaw: lerp(0.22, -0.20, p),
          pitch: 0.055,
          zoom: 1.03,
          panX: px,
          panY: py,
        });
      } else {
        const p = smoothstep((t - 9.0) / 4.0);
        engine.setExplode(lerp(0.30, 0.0, p));
        engine.setCameraTarget({
          yaw: lerp(-0.20, 0.0, p),
          pitch: lerp(0.055, 0.0, p),
          zoom: lerp(1.03, 1.14, p),
          panX: px,
          panY: py,
        });
      }
    },
  },
};
