from __future__ import annotations

import argparse
import json
import mimetypes
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


CONTROL_MODES = {"auto", "manual", "park"}
CONTROL_COMMAND_RE = re.compile(r"^[A-Z0-9,_-]{0,64}$")


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>K1 YOLO 光伏视觉控制台</title>
  <style>
    :root {
      --paper: #f7f0d8;
      --mist: #e8f1df;
      --ink: #182018;
      --soft: #607164;
      --line: rgba(80, 101, 72, 0.22);
      --card: rgba(255, 252, 245, 0.82);
      --green: #1b7a50;
      --green-deep: #11563a;
      --amber: #b26a10;
      --red: #af3e39;
      --blue: #2e6b8e;
      --shadow: 0 22px 60px rgba(39, 57, 32, 0.16);
      --radius: 24px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      font-family: "Noto Serif SC", "Source Han Serif SC", "Microsoft YaHei", serif;
      background:
        radial-gradient(circle at 10% 10%, rgba(255, 213, 87, 0.42), transparent 24rem),
        radial-gradient(circle at 88% 12%, rgba(39, 108, 75, 0.18), transparent 26rem),
        linear-gradient(135deg, var(--paper) 0%, var(--mist) 60%, #dde8cf 100%);
    }
    .shell {
      width: min(1420px, calc(100vw - 28px));
      margin: 0 auto;
      padding: 24px 0 34px;
    }
    .hero {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 18px;
      align-items: end;
      margin-bottom: 16px;
    }
    h1 {
      margin: 0;
      font-size: clamp(30px, 4vw, 54px);
      line-height: 0.98;
      letter-spacing: -0.055em;
    }
    .sub {
      margin-top: 10px;
      color: var(--soft);
      font-size: 15px;
    }
    .health {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.62);
      border-radius: 999px;
      padding: 10px 14px;
      font-weight: 800;
      box-shadow: 0 10px 28px rgba(47, 67, 43, 0.10);
    }
    .dot {
      width: 11px;
      height: 11px;
      border-radius: 999px;
      background: var(--red);
      box-shadow: 0 0 0 6px rgba(175, 62, 57, 0.12);
    }
    .ok .dot {
      background: var(--green);
      box-shadow: 0 0 0 6px rgba(27, 122, 80, 0.14);
    }
    .tile-grid {
      display: grid;
      grid-template-columns: repeat(7, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }
    .tile, .card {
      border: 1px solid var(--line);
      background: var(--card);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(12px);
    }
    .tile { padding: 12px 14px; min-height: 86px; }
    .card { overflow: hidden; }
    .card-pad { padding: 18px; }
    .label {
      color: var(--soft);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      font-weight: 700;
    }
    .value {
      margin-top: 7px;
      font-size: 24px;
      line-height: 1.05;
      font-weight: 900;
      word-break: break-word;
    }
    .small { font-size: 14px; line-height: 1.45; }
    .good { color: var(--green); }
    .warn { color: var(--amber); }
    .bad { color: var(--red); }
    .mono { font-family: "Cascadia Mono", "Consolas", monospace; }
    .main-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(390px, 0.82fr);
      gap: 16px;
      align-items: start;
    }
    .stack { display: grid; gap: 16px; }
    .section-title {
      margin: 0 0 12px;
      font-size: 20px;
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: center;
    }
    .source {
      display: inline-flex;
      padding: 4px 8px;
      border-radius: 999px;
      background: rgba(27, 122, 80, 0.10);
      color: var(--green-deep);
      font-size: 12px;
      font-weight: 800;
    }
    .shot-wrap {
      position: relative;
      background: #101610;
    }
    .shot {
      width: 100%;
      aspect-ratio: 4 / 3;
      display: block;
      object-fit: contain;
    }
    .shot-badge {
      position: absolute;
      left: 14px;
      bottom: 14px;
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 7px 10px;
      border-radius: 999px;
      background: rgba(12, 18, 13, 0.70);
      color: #fff;
      font-size: 13px;
      font-weight: 800;
      backdrop-filter: blur(8px);
    }
    .legend {
      padding: 12px 16px 16px;
      color: var(--soft);
      font-size: 13px;
    }
    .target-card {
      padding: 16px;
      border-radius: 20px;
      background: linear-gradient(135deg, rgba(255, 255, 255, 0.74), rgba(244, 249, 235, 0.70));
      border: 1px solid var(--line);
    }
    .target-line {
      display: grid;
      grid-template-columns: 92px 1fr;
      gap: 8px;
      margin-top: 8px;
      align-items: center;
    }
    .bar {
      position: relative;
      height: 11px;
      border-radius: 999px;
      overflow: hidden;
      background: rgba(90, 104, 82, 0.16);
    }
    .bar > span {
      display: block;
      height: 100%;
      width: 0%;
      border-radius: inherit;
      background: linear-gradient(90deg, #d89d21, #fff176);
    }
    .mini-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .mini-box {
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.56);
      border-radius: 18px;
      padding: 13px;
    }
    .control-panel {
      display: grid;
      gap: 14px;
    }
    .preset-row,
    .quick-row {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
    }
    .quick-row { grid-template-columns: repeat(4, 1fr); }
    .control-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      align-items: stretch;
    }
    .ctrl-btn {
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.78);
      border-radius: 18px;
      color: var(--ink);
      min-height: 58px;
      font-size: 15px;
      font-weight: 900;
      cursor: pointer;
      transition: transform 120ms ease, box-shadow 120ms ease, background 120ms ease;
      box-shadow: 0 8px 18px rgba(32, 48, 28, 0.10);
    }
    .ctrl-btn:hover {
      transform: translateY(-1px);
      box-shadow: 0 14px 28px rgba(32, 48, 28, 0.14);
    }
    .ctrl-btn:active { transform: translateY(0); }
    .ctrl-btn.good { color: #fff; background: linear-gradient(135deg, #1f8257, #15563c); }
    .ctrl-btn.warn { color: #fff; background: linear-gradient(135deg, #c47c1f, #9d5912); }
    .ctrl-btn.bad { color: #fff; background: linear-gradient(135deg, #ba4b3f, #8f332d); }
    .ctrl-btn.blue { color: #fff; background: linear-gradient(135deg, #3e80a8, #235875); }
    .ctrl-pad {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      align-items: center;
    }
    .ctrl-pad .spacer { min-height: 1px; }
    .slider-box {
      display: grid;
      gap: 8px;
      padding: 14px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.60);
    }
    .range-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      align-items: center;
    }
    input[type="range"] { width: 100%; accent-color: #1f7f55; }
    .status-note {
      min-height: 40px;
      padding: 11px 13px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.62);
      border: 1px solid var(--line);
      color: var(--soft);
      font-size: 13px;
      line-height: 1.5;
    }
    .detections {
      display: grid;
      gap: 10px;
    }
    .det {
      display: grid;
      grid-template-columns: 92px minmax(0, 1fr);
      gap: 12px;
      padding: 12px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.58);
    }
    .det-name {
      font-weight: 900;
      font-size: 17px;
    }
    .det-meta {
      color: var(--soft);
      font-size: 13px;
      margin-top: 3px;
    }
    pre {
      margin: 0;
      padding: 14px;
      max-height: 300px;
      overflow: auto;
      background: rgba(18, 28, 20, 0.94);
      color: #dff3d8;
      border-radius: 18px;
      font-size: 12px;
    }
    @media (max-width: 1120px) {
      .main-grid, .hero { grid-template-columns: 1fr; }
      .tile-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    }
    @media (max-width: 720px) {
      .tile-grid, .quick-row, .preset-row, .control-grid, .mini-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .det { grid-template-columns: 1fr; }
      .value { font-size: 20px; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <header class="hero">
      <div>
        <h1>K1 YOLO 光伏视觉控制台</h1>
        <div class="sub">同一页面同时查看检测状态、当前目标、云台控制增量，并可直接手动点动/驻停/恢复自动追光。</div>
      </div>
      <div id="health" class="health"><span class="dot"></span><span>连接中...</span></div>
    </header>

    <section class="tile-grid">
      <div class="tile"><div class="label">摄像头</div><div id="camera" class="value">--</div></div>
      <div class="tile"><div class="label">视觉模式</div><div id="controlMode" class="value">--</div></div>
      <div class="tile"><div class="label">操作模式</div><div id="operatorMode" class="value">--</div></div>
      <div class="tile"><div class="label">稳定目标</div><div id="stable" class="value">--</div></div>
      <div class="tile"><div class="label">推理耗时</div><div id="infer" class="value">--</div></div>
      <div class="tile"><div class="label">状态延迟</div><div id="age" class="value">--</div></div>
      <div class="tile"><div class="label">当前指令</div><div id="currentCommand" class="value small mono">--</div></div>
    </section>

    <main class="main-grid">
      <section class="stack">
        <section class="card">
          <div class="shot-wrap">
            <img id="snapshot" class="shot" src="/snapshot.jpg" alt="YOLO snapshot" />
            <div class="shot-badge">
              <span class="badge">Pan <span id="panBadge" class="mono">--</span></span>
              <span class="badge">Tilt <span id="tiltBadge" class="mono">--</span></span>
              <span class="badge">Frame <span id="frameBadge" class="mono">--</span></span>
            </div>
          </div>
          <div class="legend">黄框为太阳/强光，绿框为光伏板，红框为反光。方向键也可直接手动点动云台。</div>
        </section>

        <section class="card card-pad">
          <h2 class="section-title">检测结果 <span id="detCount" class="source">0 项</span></h2>
          <div id="detections" class="detections"></div>
        </section>

        <section class="card card-pad">
          <h2 class="section-title">原始 JSON</h2>
          <pre id="raw">{}</pre>
        </section>
      </section>

      <aside class="stack">
        <section class="card card-pad">
          <h2 class="section-title">当前目标 <span id="targetState" class="source">--</span></h2>
          <div id="target" class="target-card small">暂无稳定目标</div>
          <div class="target-line"><div class="label">亮度</div><div class="bar"><span id="targetBrightnessBar"></span></div></div>
          <div class="target-line"><div class="label">置信度</div><div class="bar"><span id="targetConfidenceBar"></span></div></div>
        </section>

        <section class="card card-pad">
          <h2 class="section-title">云台状态</h2>
          <div class="mini-grid">
            <div class="mini-box"><div class="label">Pan 增量</div><div id="pan" class="value mono">--</div></div>
            <div class="mini-box"><div class="label">Tilt 增量</div><div id="tilt" class="value mono">--</div></div>
            <div class="mini-box"><div class="label">连续命中</div><div id="hits" class="value mono">--</div></div>
            <div class="mini-box"><div class="label">丢失帧数</div><div id="misses" class="value mono">--</div></div>
          </div>
        </section>

        <section class="card card-pad">
          <h2 class="section-title">手动控制</h2>
          <div class="control-panel">
            <div class="preset-row">
              <button class="ctrl-btn good" data-action="auto">恢复自动</button>
              <button class="ctrl-btn bad" data-action="park">驻停云台</button>
              <button class="ctrl-btn blue" data-action="center">回中位</button>
            </div>

            <div class="slider-box">
              <div class="range-row">
                <div class="label">点动角度</div>
                <div id="stepValue" class="mono">6 deg</div>
              </div>
              <input id="manualStep" type="range" min="1" max="20" step="1" value="6" />
              <div class="range-row">
                <div class="label">持续时间</div>
                <div id="holdValue" class="mono">0.45 s</div>
              </div>
              <input id="manualHold" type="range" min="150" max="1200" step="50" value="450" />
            </div>

            <div class="ctrl-pad">
              <div class="spacer"></div>
              <button class="ctrl-btn blue" data-action="up">上</button>
              <div class="spacer"></div>
              <button class="ctrl-btn blue" data-action="left">左</button>
              <button class="ctrl-btn warn" data-action="stop">停</button>
              <button class="ctrl-btn blue" data-action="right">右</button>
              <div class="spacer"></div>
              <button class="ctrl-btn blue" data-action="down">下</button>
              <div class="spacer"></div>
            </div>

            <div class="quick-row">
              <button class="ctrl-btn" data-action="ping">PING</button>
              <button class="ctrl-btn" data-action="get">GET</button>
              <button class="ctrl-btn" data-action="track-small">小步</button>
              <button class="ctrl-btn" data-action="track-big">大步</button>
            </div>

            <div id="controlNote" class="status-note">点击方向按钮即可通过常驻服务给 STM32 发指令，自动追光不需要停服务。</div>
          </div>
        </section>
      </aside>
    </main>
  </div>

  <script>
    const byId = (id) => document.getElementById(id);
    const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
    const fmt = (v, suffix = "") => (v === null || v === undefined ? "--" : `${v}${suffix}`);
    const refreshIntervalMs = 220;
    let refreshInFlight = false;
    let lastSnapshotFrame = null;

    function setHealth(ok, text) {
      const el = byId("health");
      el.className = ok ? "health ok" : "health";
      el.querySelector("span:last-child").textContent = text;
    }

    function valueClass(mode) {
      if (mode === "track" || mode === "auto") return "good";
      if (mode === "manual" || mode === "search") return "warn";
      if (mode === "park" || mode === "hold") return "bad";
      return "";
    }

    function setBar(id, value, maxValue) {
      const pct = clamp((Number(value || 0) / maxValue) * 100, 0, 100);
      byId(id).style.width = `${pct}%`;
    }

    function sourceLabel(source) {
      return source === "bright_fallback" ? "强光兜底" : "YOLO";
    }

    function note(text, bad = false) {
      const el = byId("controlNote");
      el.textContent = text;
      el.style.color = bad ? "var(--red)" : "var(--soft)";
    }

    function controlStep() {
      return Number(byId("manualStep").value);
    }

    function controlHoldSec() {
      return Number(byId("manualHold").value) / 1000;
    }

    function syncSliders() {
      byId("stepValue").textContent = `${controlStep()} deg`;
      byId("holdValue").textContent = `${controlHoldSec().toFixed(2)} s`;
    }

    function renderTarget(status) {
      const target = status.target;
      byId("targetState").textContent = target ? sourceLabel(target.source || "yolo") : "无目标";
      if (!target) {
        byId("target").textContent = "暂无稳定目标";
        setBar("targetBrightnessBar", 0, 255);
        setBar("targetConfidenceBar", 0, 1);
        return;
      }
      byId("target").innerHTML = `
        <strong>${target.class_name}</strong>
        <div class="small mono">conf=${target.confidence} brightness=${target.brightness || "--"}</div>
        <div class="small mono">x=${target.center_x} y=${target.center_y} source=${target.source || "yolo"}</div>
      `;
      setBar("targetBrightnessBar", target.brightness || 0, 255);
      setBar("targetConfidenceBar", target.confidence || 0, 1);
    }

    function renderDetections(detections) {
      byId("detCount").textContent = `${detections.length} 项`;
      byId("detections").innerHTML = detections.length ? detections.map((item) => {
        const brightness = Number(item.brightness || 0);
        const brightnessPct = clamp((brightness / 255) * 100, 0, 100);
        return `
          <div class="det">
            <div>
              <div class="det-name">${item.class_name}</div>
              <div class="source">${sourceLabel(item.source || "yolo")}</div>
            </div>
            <div>
              <div class="det-meta mono">conf=${item.confidence} bright=${item.brightness || "--"} x=${item.center_x} y=${item.center_y}</div>
              <div class="bar" style="margin-top:9px"><span style="width:${brightnessPct}%"></span></div>
            </div>
          </div>
        `;
      }).join("") : `<div class="target-card">当前无检测框</div>`;
    }

    function renderControlState(control, searchState) {
      const mode = control?.mode || "auto";
      const searchActive = Boolean(searchState?.active);
      byId("operatorMode").textContent = searchActive ? "search" : mode;
      byId("operatorMode").className = `value ${valueClass(searchActive ? "search" : mode)}`;
      byId("currentCommand").textContent = searchActive
        ? `SERVO,${searchState?.target_pan ?? "--"},${searchState?.tilt ?? "--"}`
        : (control?.command || "--");
      if (searchActive) {
        note(`自动找光中：pan=${searchState?.target_pan ?? "--"} step=${searchState?.step_deg ?? "--"} interval=${searchState?.interval_sec ?? "--"}s`);
        return;
      }
      if (control?.label) {
        const age = control.age_sec === null || control.age_sec === undefined ? "--" : `${control.age_sec.toFixed(2)}s`;
        note(`最近指令：${control.label} | mode=${mode} | age=${age}`);
      } else if (mode === "park") {
        note("当前为驻停模式，点击恢复自动后会重新进入自动追光。");
      }
    }

    async function postControl(payload) {
      const res = await fetch("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!data.ok) {
        throw new Error(data.error || "control failed");
      }
      renderControlState(data.control_state || {}, null);
      note(`已发送：${data.control_state?.label || data.control_state?.command || "control"}`);
      return data;
    }

    function sendManual(dx, dy, label, holdScale = 1.0) {
      const step = controlStep();
      const holdSec = controlHoldSec() * holdScale;
      const command = `STEP,${Math.round(dx * step)},${Math.round(dy * step)}`;
      return postControl({ mode: "manual", command, hold_sec: holdSec, label });
    }

    function dispatchAction(action) {
      if (action === "auto") return postControl({ mode: "auto", command: "GET", hold_sec: 0.2, label: "恢复自动" });
      if (action === "park") return postControl({ mode: "park", command: "PARK", hold_sec: 0, label: "驻停云台" });
      if (action === "center") return postControl({ mode: "manual", command: "SERVO,90,90", hold_sec: 0.25, label: "回中位" });
      if (action === "stop") return postControl({ mode: "manual", command: "HOLD", hold_sec: 0.25, label: "手动保持" });
      if (action === "ping") return postControl({ mode: "manual", command: "PING", hold_sec: 0.2, label: "PING" });
      if (action === "get") return postControl({ mode: "manual", command: "GET", hold_sec: 0.2, label: "GET" });
      if (action === "track-small") return postControl({ mode: "manual", command: "STEP,3,0", hold_sec: 0.25, label: "小步测试" });
      if (action === "track-big") return postControl({ mode: "manual", command: "STEP,8,0", hold_sec: 0.35, label: "大步测试" });
      if (action === "up") return sendManual(0, -1, "向上点动");
      if (action === "down") return sendManual(0, 1, "向下点动");
      if (action === "left") return sendManual(-1, 0, "向左点动");
      if (action === "right") return sendManual(1, 0, "向右点动");
      return Promise.resolve();
    }

    function updateSnapshot(frameCount) {
      if (frameCount === lastSnapshotFrame) return;
      lastSnapshotFrame = frameCount;
      const nextSrc = `/snapshot.jpg?frame=${encodeURIComponent(frameCount ?? "")}&t=${Date.now()}`;
      const image = new Image();
      image.onload = () => {
        byId("snapshot").src = nextSrc;
      };
      image.src = nextSrc;
    }

    async function refresh() {
      if (refreshInFlight) return;
      refreshInFlight = true;
      try {
        const res = await fetch(`/api/status?t=${Date.now()}`);
        const data = await res.json();
        if (!data.ok) throw new Error(data.error || "status unavailable");
        const status = data.status;
        const detections = status.detections || [];
        setHealth(true, "服务在线");
        byId("camera").textContent = status.camera_ok ? "OK" : "异常";
        byId("camera").className = `value ${status.camera_ok ? "good" : "bad"}`;
        byId("controlMode").textContent = status.control_mode || "--";
        byId("controlMode").className = `value ${valueClass(status.control_mode)}`;
        byId("stable").textContent = status.target_stable ? "已锁定" : "未锁定";
        byId("stable").className = `value ${status.target_stable ? "good" : "warn"}`;
        byId("infer").textContent = fmt(status.infer_ms, " ms");
        byId("age").textContent = fmt(data.age_sec, " s");
        byId("pan").textContent = fmt(status.command_pan_delta);
        byId("tilt").textContent = fmt(status.command_tilt_delta);
        byId("hits").textContent = fmt(status.target_hits);
        byId("misses").textContent = fmt(status.target_misses);
        byId("panBadge").textContent = fmt(status.command_pan_delta);
        byId("tiltBadge").textContent = fmt(status.command_tilt_delta);
        byId("frameBadge").textContent = fmt(status.frame_count);
        renderTarget(status);
        renderDetections(detections);
        renderControlState(data.control_state || status.dashboard_control || {}, status.gimbal_search || null);
        byId("raw").textContent = JSON.stringify(status, null, 2);
        updateSnapshot(status.frame_count);
      } catch (err) {
        setHealth(false, `异常：${err.message}`);
      } finally {
        refreshInFlight = false;
      }
    }

    document.querySelectorAll("[data-action]").forEach((button) => {
      button.addEventListener("click", async () => {
        try {
          await dispatchAction(button.dataset.action);
        } catch (err) {
          note(`发送失败：${err.message}`, true);
        }
      });
    });

    byId("manualStep").addEventListener("input", syncSliders);
    byId("manualHold").addEventListener("input", syncSliders);
    document.addEventListener("keydown", async (event) => {
      if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) {
        return;
      }
      const mapping = {
        ArrowUp: "up",
        ArrowDown: "down",
        ArrowLeft: "left",
        ArrowRight: "right",
        " ": "stop",
      };
      const action = mapping[event.key];
      if (!action) return;
      event.preventDefault();
      try {
        await dispatchAction(action);
      } catch (err) {
        note(`发送失败：${err.message}`, true);
      }
    });

    syncSliders();
    refresh();
    setInterval(refresh, refreshIntervalMs);
  </script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    app_dir: Path

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif parsed.path == "/api/status":
            self._send_json(self._status_payload())
        elif parsed.path == "/api/control-state":
            self._send_json({"ok": True, "control_state": self._load_control_state()})
        elif parsed.path == "/api/logs":
            self._send_json({"ok": True, "lines": self._tail_log()})
        elif parsed.path == "/snapshot.jpg":
            self._send_file(self.app_dir / "run" / "yolo_snapshot.jpg")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/control":
            self._send_json(self._handle_control_post())
            return
        self.send_error(404)

    def log_message(self, fmt: str, *args) -> None:
        return

    def _handle_control_post(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        try:
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            return {"ok": False, "error": "invalid json body"}

        mode = str(payload.get("mode", "manual")).strip().lower()
        if mode not in CONTROL_MODES:
            return {"ok": False, "error": f"invalid mode: {mode}"}

        command = str(payload.get("command", "")).strip().upper()
        if command and CONTROL_COMMAND_RE.fullmatch(command) is None:
            return {"ok": False, "error": "invalid command format"}

        label = str(payload.get("label", "")).strip()[:48]
        try:
            hold_sec = float(payload.get("hold_sec", 0.45))
        except Exception:
            hold_sec = 0.45
        hold_sec = max(0.0, min(6.0, hold_sec))

        control_state = {
            "mode": mode,
            "command": command,
            "label": label,
            "hold_sec": hold_sec,
            "updated_at": round(time.time(), 4),
            "request_id": str(int(time.time() * 1000)),
        }
        self._write_control_state(control_state)
        return {"ok": True, "control_state": self._load_control_state()}

    def _status_payload(self) -> dict:
        path = self.app_dir / "run" / "yolo_status.json"
        if not path.exists():
            return {"ok": False, "error": "status file not found"}
        status = json.loads(path.read_text(encoding="utf-8"))
        written_at = float(status.get("status_written_at", 0))
        return {
            "ok": True,
            "age_sec": round(time.time() - written_at, 2),
            "status": status,
            "control_state": self._load_control_state(),
        }

    def _control_path(self) -> Path:
        return self.app_dir / "run" / "dashboard_control.json"

    def _load_control_state(self) -> dict:
        path = self._control_path()
        default = {
            "mode": "auto",
            "command": "",
            "label": "",
            "hold_sec": 0.0,
            "updated_at": 0.0,
            "request_id": "",
            "active": False,
            "age_sec": None,
        }
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except Exception:
            return {**default, "mode": "error"}

        updated_at = float(payload.get("updated_at", 0) or 0)
        hold_sec = float(payload.get("hold_sec", 0) or 0)
        age_sec = time.time() - updated_at if updated_at else None
        mode = str(payload.get("mode", "auto")).lower()
        active = mode == "park" or (mode == "manual" and updated_at and time.time() <= updated_at + hold_sec)
        return {
            "mode": mode,
            "command": str(payload.get("command", "")).upper(),
            "label": str(payload.get("label", "")),
            "hold_sec": hold_sec,
            "updated_at": updated_at,
            "request_id": str(payload.get("request_id", "")),
            "active": active,
            "age_sec": round(age_sec, 3) if age_sec is not None else None,
        }

    def _write_control_state(self, payload: dict) -> None:
        path = self._control_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(path)

    def _tail_log(self, limit: int = 40) -> list[str]:
        path = self.app_dir / "logs" / "yolo_service.log"
        if not path.exists():
            return []
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]

    def _send_file(self, path: Path) -> None:
        if not path.exists():
            self.send_error(404)
            return
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self._send_bytes(path.read_bytes(), content_type)

    def _send_json(self, payload: dict) -> None:
        self._send_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _send_bytes(self, data: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="K1 YOLO dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--app-dir", default="/home/xkm/k1_yolo_deploy")
    args = parser.parse_args()

    DashboardHandler.app_dir = Path(args.app_dir)
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Serving K1 YOLO dashboard on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

