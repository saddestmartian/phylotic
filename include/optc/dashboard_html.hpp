#pragma once
// Embedded Zero-Dependency Real-Time Telemetry Cockpit for Phylotic (`GET /`)
// Served directly by the single phylotic binary at http://127.0.0.1:<port>/
// Split into constexpr parts to stay well below MSVC's 64 KiB single-string-literal limit (C2026).

#include <cstddef>

namespace optc {

static constexpr const char* kPhyloticDashboardHtmlPart0 = R"PHYLOTIC_P0(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Phylotic — Live Blackwell Telemetry Cockpit</title>
<style>
  :root {
    --bg: #070a10;
    --navy: #080d1a;
    --panel: #0e1420;
    --panel2: #121a2a;
    --border: #1e2a42;
    --text: #e6eefc;
    --muted: #8a9bb8;
    --accent: #38bdf8;
    --accent2: #a78bfa;
    --green: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 20% 0%, #0f1b33 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
    padding: 18px 24px 40px;
  }
  .wrap { max-width: 1380px; margin: 0 auto; }
  header {
    display: flex; flex-direction: column; gap: 12px;
    padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }
  .hdr-top {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  }
  .hdr-actions {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
    background: rgba(14, 20, 32, 0.85); border: 1px solid var(--border); border-radius: 12px;
    padding: 9px 12px;
  }
  .model-ctrl { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; flex: 1 1 380px; }
  .ctrl-lbl { font-size: 11px; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); font-weight: 600; }
  select.model-select {
    background: #080d1a; color: var(--text); border: 1px solid #2b3f63; border-radius: 8px;
    padding: 7px 10px; font-size: 12px; font-weight: 600; min-width: 240px; max-width: 420px;
    cursor: pointer; outline: none;
  }
  select.model-select:focus { border-color: var(--accent); }
  .cta-group { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .switch-prog-wrap, .bench-prog-wrap {
    display: none; align-items: center; gap: 10px; width: 100%;
    padding-top: 6px; border-top: 1px solid rgba(30, 42, 66, 0.7);
    font-size: 11.5px; color: var(--accent); font-variant-numeric: tabular-nums;
  }
  .switch-prog-wrap.visible, .bench-prog-wrap.visible { display: flex; }
  .prog-track {
    flex: 1 1 180px; height: 6px; background: #1a2438; border-radius: 99px; overflow: hidden;
  }
  .prog-fill {
    height: 100%; width: 0%; transition: width .22s ease;
    background: linear-gradient(90deg, var(--accent), var(--green));
  }
  .prog-fill.err { background: var(--rose); }

  .brand { display: flex; align-items: center; gap: 12px; }
  .dot {
    width: 12px; height: 12px; border-radius: 50%; background: var(--green);
    box-shadow: 0 0 12px var(--green);
  }
  .dot.busy { background: var(--accent); box-shadow: 0 0 16px var(--accent); animation: pulse 0.8s infinite alternate; }
  .dot.switching { background: var(--amber); box-shadow: 0 0 16px var(--amber); animation: pulse 0.55s infinite alternate; }
  @keyframes pulse { from { opacity: .55; transform: scale(.9); } to { opacity: 1; transform: scale(1.2); } }
  @keyframes livePing {
    0% { transform: translate(-50%, -50%) scale(0.75); opacity: 0.9; }
    100% { transform: translate(-50%, -50%) scale(2.5); opacity: 0; }
  }
  h1 { font-size: 22px; font-weight: 700; letter-spacing: .04em; }
  h1 span { color: var(--accent); font-weight: 400; font-size: 13px; margin-left: 8px; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 999px;
    padding: 5px 11px; font-size: 12px; color: var(--muted);
    display: inline-flex; align-items: center; gap: 5px;
  }
  .pill strong { color: var(--text); font-weight: 600; }
  .jane-badge {
    display: inline-block; padding: 1px 6px; border-radius: 999px;
    font-size: 10px; font-weight: 700; letter-spacing: .04em;
    background: rgba(167, 139, 250, 0.16); color: var(--accent2);
    border: 1px solid rgba(167, 139, 250, 0.34);
  }

  .grid-kpi {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 14px; margin-bottom: 18px;
  }
  .card {
    background: linear-gradient(180deg, var(--panel2) 0%, var(--panel) 100%);
    border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px;
  }
  .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }
  .kpi-val {
    font-size: 32px; font-weight: 800; margin-top: 6px; font-variant-numeric: tabular-nums;
    background: linear-gradient(90deg, #fff 0%, var(--accent) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1.15;
  }
  .kpi-val.compact { font-size: 22px; padding-top: 6px; padding-bottom: 2px; }
  .kpi-val.green { background: linear-gradient(90deg, #fff 0%, var(--green) 100%); -webkit-background-clip: text; }
  .kpi-val.amber { background: linear-gradient(90deg, #fff 0%, var(--amber) 100%); -webkit-background-clip: text; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 6px; font-variant-numeric: tabular-nums; }

  .bar-bg { height: 7px; background: #1a2438; border-radius: 99px; overflow: hidden; margin-top: 8px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); width: 0%; transition: width .25s ease; }
  .bar-bg.ctx-bar-bg { height: 5px; margin-top: 4px; }
  .bar-fill.ctx { background: linear-gradient(90deg, var(--green), var(--accent)); }
  .ctx-row {
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
    font-size: 11px; color: var(--muted); margin-top: 8px; font-variant-numeric: tabular-nums;
  }
  .ctx-cache-tag {
    color: var(--green); font-weight: 600; font-size: 10.5px;
    background: rgba(52, 211, 153, 0.12); border: 1px solid rgba(52, 211, 153, 0.28);
    border-radius: 999px; padding: 1px 6px; white-space: nowrap;
  }
  .ctx-cache-tag.cold {
    color: var(--muted); background: rgba(138, 155, 184, 0.08);
    border-color: rgba(138, 155, 184, 0.18);
  }

  .spec-ribbon {
    display: flex; gap: 2px; height: 6px; background: #1a2438;
    border-radius: 99px; overflow: hidden; margin-top: 9px;
  }
  .spec-seg { height: 100%; transition: width .25s ease; width: 0%; }
  .spec-seg.dmtp { background: linear-gradient(90deg, #38bdf8, #818cf8); }
  .spec-seg.sam { background: linear-gradient(90deg, #34d399, #fbbf24); box-shadow: 0 0 10px rgba(251, 191, 36, 0.55); }
  .spec-seg.t1 { background: #fb7185; }
  .spec-chips {
    display: flex; flex-wrap: wrap; gap: 6px; margin-top: 7px; font-variant-numeric: tabular-nums;
  }
  .spec-chip {
    font-size: 10.5px; font-weight: 600; padding: 2px 7px; border-radius: 6px;
    background: rgba(56, 189, 248, 0.10); color: #93c5fd;
    border: 1px solid rgba(56, 189, 248, 0.22);
  }
  .spec-chip.sam-idle {
    background: rgba(138, 155, 184, 0.08); color: var(--muted);
    border-color: rgba(138, 155, 184, 0.2);
  }
  .spec-chip.sam-hot {
    background: linear-gradient(90deg, rgba(52, 211, 153, 0.22), rgba(251, 191, 36, 0.24));
    color: #fde68a; border-color: rgba(251, 191, 36, 0.6);
    box-shadow: 0 0 10px rgba(52, 211, 153, 0.25);
  }
  .spec-chip.t1-chip {
    background: rgba(251, 113, 133, 0.12); color: #fda4af;
    border-color: rgba(251, 113, 133, 0.3);
  }

  .two-col { display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; margin-bottom: 18px; }
  @media (max-width: 960px) { .two-col { grid-template-columns: 1fr; } }

  .section-title {
    font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted);
    margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }

  .spark-wrap {
    position: relative; width: 100%; height: 128px; cursor: crosshair; user-select: none;
  }
  svg.spark { width: 100%; height: 100%; display: block; }
  .spark-guide {
    position: absolute; top: 4px; bottom: 6px; width: 1px;
    background: rgba(230, 238, 252, 0.24); pointer-events: none; display: none;
  }
  .spark-hover-dot {
    position: absolute; width: 9px; height: 9px; border-radius: 50%;
    transform: translate(-50%, -50%); pointer-events: none; display: none;
    border: 2px solid #070a10;
  }
  .spark-hover-dot.dec { background: #38bdf8; box-shadow: 0 0 10px #38bdf8; }
  .spark-hover-dot.pp { background: #34d399; box-shadow: 0 0 10px #34d399; }
  .spark-live-node {
    position: absolute; pointer-events: none; display: none; z-index: 2;
  }
  .spark-live-node .ring {
    position: absolute; left: 0; top: 0; width: 14px; height: 14px; border-radius: 50%;
    border: 2px solid #38bdf8; animation: livePing 1.15s cubic-bezier(0, 0, 0.2, 1) infinite;
  }
  .spark-live-node .core {
    position: absolute; left: 0; top: 0; width: 9px; height: 9px; border-radius: 50%;
    transform: translate(-50%, -50%); background: #38bdf8;
    border: 2px solid #e6eefc; box-shadow: 0 0 14px #38bdf8;
  }
  .spark-tip {
    position: absolute; z-index: 10; pointer-events: none; display: none;
    background: rgba(8, 13, 22, 0.95); border: 1px solid #2b3f63; border-radius: 8px;
    padding: 6px 10px; font-size: 11px; color: var(--text); white-space: nowrap;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55); font-variant-numeric: tabular-nums;
  }
  .spark-tip .tip-live { color: #38bdf8; font-weight: 700; }
  .spark-tip .tip-sam { color: #fbbf24; font-weight: 700; }

  .claims { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
  .claim {
    background: rgba(255,255,255,0.02); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px;
  }
  .claim .c-name { font-size: 11px; color: var(--muted); }
  .claim .c-ref { font-size: 15px; font-weight: 700; color: var(--green); margin-top: 3px; }
  .claim .c-live { font-size: 11px; color: var(--accent); margin-top: 2px; font-variant-numeric: tabular-nums; }

  .preset-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 8px;
  }
  .preset-lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; margin-right: 2px; }
  .preset-pill {
    background: rgba(23, 35, 58, 0.8); color: var(--muted); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 10px; font-size: 11px; font-weight: 600;
    cursor: pointer; transition: all .15s ease;
  }
  .preset-pill:hover:not(:disabled) { color: var(--text); border-color: var(--accent); background: #1a2944; }
  .preset-pill.active {
    color: #fff; border-color: var(--accent);
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.24), rgba(167, 139, 250, 0.22));
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.18);
  }
  .preset-meta {
    margin-left: auto; font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums;
  }

  .console-controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  button {
    background: #17233a; color: var(--text); border: 1px solid #2b3f63;
    border-radius: 8px; padding: 7px 12px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: all .15s ease;
  }
  button:hover:not(:disabled) { background: #1f3152; border-color: var(--accent); }
  button.primary { background: linear-gradient(90deg, #0284c7, #6366f1); border-color: transparent; }
  button.primary:hover:not(:disabled) { filter: brightness(1.12); }
  button.emerald {
    background: linear-gradient(90deg, #059669, #0284c7); border-color: transparent; color: #fff;
  }
  button.emerald:hover:not(:disabled) { filter: brightness(1.12); }
  button.ghost { background: transparent; border-color: #2b3f63; color: var(--muted); }
  button.ghost:hover:not(:disabled) { color: var(--text); border-color: var(--rose); background: rgba(251, 113, 133, 0.08); }
  button:disabled { opacity: .42; cursor: not-allowed; }
  textarea {
    width: 100%; background: #080d16; color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; font-size: 13px; font-family: inherit;
    resize: vertical; min-height: 76px; margin-bottom: 10px;
  }
  .out-box {
    background: #06090f; border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px; line-height: 1.5; max-height: 220px; overflow-y: auto;
    white-space: pre-wrap; color: #cfe1ff;
  }

  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 8px 9px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }
  tr:hover td { background: rgba(56, 189, 248, 0.04); }
  .tag {
    display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600;
    background: rgba(52, 211, 153, .14); color: var(--green);
  }
  .pp-cache { color: #34d399; font-size: 11px; font-weight: 700; white-space: nowrap; }
  .pp-partial { color: #6ee7b7; font-size: 11px; font-weight: 600; white-space: nowrap; }
  .muted-pct { color: var(--muted); font-size: 10.5px; }
  .sam-mini {
    display: inline-block; margin-left: 4px; padding: 1px 5px; border-radius: 4px;
    font-size: 9.5px; font-weight: 700; letter-spacing: .03em;
    background: linear-gradient(90deg, rgba(52, 211, 153, 0.22), rgba(251, 191, 36, 0.24));
    color: #fde68a; border: 1px solid rgba(251, 191, 36, 0.55); vertical-align: middle;
  }

  /* Share Perf Modal */
  .modal-backdrop {
    position: fixed; inset: 0; z-index: 100; display: none;
    align-items: center; justify-content: center; padding: 20px;
    background: rgba(3, 6, 14, 0.82); backdrop-filter: blur(8px);
  }
  .modal-backdrop.open { display: flex; }
  .modal-card {
    width: 100%; max-width: 960px; background: #0c1220; border: 1px solid #2b3f63;
    border-radius: 16px; padding: 18px 20px; box-shadow: 0 24px 64px rgba(0, 0, 0, 0.65);
  }
  .modal-hdr {
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;
  }
  .modal-title { font-size: 15px; font-weight: 700; color: var(--text); }
  .canvas-frame {
    width: 100%; border-radius: 12px; overflow: hidden; border: 1px solid #243554;
    background: #080d1a; margin-bottom: 12px;
  }
  .canvas-frame canvas { width: 100%; height: auto; display: block; }
  .share-text-preview {
    width: 100%; background: #06090f; color: #b9d3fa; border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 11px; font-size: 11.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    resize: none; min-height: 74px; margin-bottom: 12px;
  }
  .modal-actions { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 8px; }
</style>
</head>
)PHYLOTIC_P0";

static constexpr const char* kPhyloticDashboardHtmlPart1 = R"PHYLOTIC_P1(<body>
<div class="wrap">
  <header>
    <div class="hdr-top">
      <div class="brand">
        <div id="statusDot" class="dot"></div>
        <h1>PHYLOTIC <span>Live Blackwell sm_120a Telemetry Cockpit</span></h1>
      </div>
      <div class="pills">
        <div class="pill">GPU <strong id="pGpu">RTX 5090</strong></div>
        <div class="pill">Model <strong id="pModel">Qwen4-35B-A3B-MDD</strong><span class="jane-badge">.jane</span></div>
        <div class="pill">Drafter <strong id="pDrafter">—</strong></div>
        <div class="pill">KV <strong id="pKv">K8V8</strong></div>
        <div class="pill">Loop <strong id="pLoop">L1</strong></div>
        <div class="pill">Max Ctx <strong id="pMaxCtx">—</strong></div>
      </div>
    </div>

    <div class="hdr-actions">
      <div class="model-ctrl">
        <span class="ctrl-lbl">Model</span>
        <select id="modelSelect" class="model-select" onchange="onModelSelectChange()" title="Select a local .jane model from --models-dir"></select>
        <select id="kvModeSelect" class="model-select" style="max-width:110px;" onchange="onModelSelectChange()" title="Optional KV mode override on model switch">
          <option value="">KV: auto</option>
          <option value="k8v8">k8v8</option>
          <option value="k4v4">k4v4</option>
          <option value="nvfp4">nvfp4</option>
          <option value="defect">defect</option>
          <option value="bf16">bf16</option>
        </select>
        <button id="btnSwitchModel" onclick="triggerModelSwitch()" disabled>Switch Model</button>
      </div>
      <div class="cta-group">
        <button id="btnFastBench" class="emerald" onclick="runFastBenchmark()" title="Run standardized ~10-15s benchmark (Cold PP, Warm TTFT, T=0/T=1 Decode, SAM)">Run Fast Benchmark</button>
        <button id="btnSharePerf" class="primary" onclick="openShareModal()" disabled title="Run Fast Benchmark first">Share Perf</button>
        <button id="btnClearMetrics" class="ghost" onclick="resetTelemetryMetrics()" title="Clear rolling telemetry medians, sparklines, counters, and history (keeps GPU weights)">Clear</button>
      </div>
      <div id="switchProgWrap" class="switch-prog-wrap">
        <span id="switchProgLabel">Switching model...</span>
        <div class="prog-track"><div id="switchProgFill" class="prog-fill"></div></div>
        <span id="switchProgPct">0%</span>
      </div>
      <div id="benchProgWrap" class="bench-prog-wrap">
        <span id="benchProgLabel">Fast Benchmark...</span>
        <div class="prog-track"><div id="benchProgFill" class="prog-fill"></div></div>
        <span id="benchProgPct">0/5</span>
      </div>
    </div>
  </header>

  <div class="grid-kpi">
    <div class="card">
      <div id="kTpsLabel" class="kpi-label">Median Decode (tok/s)</div>
      <div id="kTps" class="kpi-val">0.0</div>
      <div id="kTpsSub" class="kpi-sub">Last: 0.0 t/s · Idle</div>
    </div>
    <div class="card">
      <div class="kpi-label">Median Prefill (pp/s)</div>
      <div id="kPp" class="kpi-val green">0</div>
      <div id="kPpSub" class="kpi-sub">Last: — · Warm: —</div>
    </div>
    <div class="card">
      <div class="kpi-label">Round Time / Spec Mix</div>
      <div id="kMsr" class="kpi-val amber">—</div>
      <div id="kMsrSub" class="kpi-sub">emit/r: — · rounds: 0</div>
      <div class="spec-ribbon" title="Speculative round breakdown (Drafter vs SAM K=63 vs T1 tail)">
        <div id="segDmtp" class="spec-seg dmtp"></div>
        <div id="segSam" class="spec-seg sam"></div>
        <div id="segT1" class="spec-seg t1"></div>
      </div>
      <div class="spec-chips">
        <span id="chipDmtp" class="spec-chip">5L DMTP 0</span>
        <span id="chipSam" class="spec-chip sam-idle">SAM K=63 0</span>
        <span id="chipT1" class="spec-chip t1-chip" style="display:none;">T1 0</span>
      </div>
    </div>
    <div class="card">
      <div class="kpi-label">VRAM &amp; Active Context</div>
      <div id="kVram" class="kpi-val">—</div>
      <div class="bar-bg"><div id="vramBar" class="bar-fill"></div></div>
      <div class="ctx-row">
        <span id="kCtxText">Ctx: idle</span>
        <span id="kCtxCache" class="ctx-cache-tag cold" style="display:none;">0% cached</span>
      </div>
      <div class="bar-bg ctx-bar-bg"><div id="ctxBar" class="bar-fill ctx"></div></div>
      <div id="kVramSub" class="kpi-sub">Session tokens: 0 · Reqs: 0</div>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <div class="section-title">
        <span>Decode (tok/s) &amp; Prefill (pp/s) History</span>
        <span id="sparkMeta" style="color:var(--accent);font-size:11px;">Waiting for requests...</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--muted);margin:-4px 0 6px;">
        <span style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;">
          <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#38bdf8;margin-right:5px;vertical-align:middle;"></span>Decode (tok/s)</span>
          <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#34d399;margin-right:5px;vertical-align:middle;"></span>Prefill (pp/s, log scale)</span>
        </span>
        <span id="sparkAxis" style="font-size:10.5px;"></span>
      </div>
      <div id="sparkWrap" class="spark-wrap">
        <svg id="sparkSvg" class="spark" viewBox="0 0 600 125" preserveAspectRatio="none">
          <defs>
            <linearGradient id="gArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.32"/>
              <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.0"/>
            </linearGradient>
            <linearGradient id="gPpArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#34d399" stop-opacity="0.18"/>
              <stop offset="100%" stop-color="#34d399" stop-opacity="0.0"/>
            </linearGradient>
          </defs>
          <line x1="0" y1="28" x2="600" y2="28" stroke="#1e2a42" stroke-width="1" stroke-dasharray="3 4"/>
          <line x1="0" y1="68" x2="600" y2="68" stroke="#1e2a42" stroke-width="1" stroke-dasharray="3 4"/>
          <line x1="0" y1="108" x2="600" y2="108" stroke="#1e2a42" stroke-width="1" stroke-dasharray="3 4"/>
          <path id="sparkPpArea" d="" fill="url(#gPpArea)"/>
          <path id="sparkArea" d="" fill="url(#gArea)"/>
          <path id="sparkPpLine" d="" fill="none" stroke="#34d399" stroke-width="2" stroke-dasharray="5 3"/>
          <path id="sparkLine" d="" fill="none" stroke="#38bdf8" stroke-width="2.5"/>
          <path id="sparkLiveTail" d="" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="4 3" stroke-linecap="round"/>
        </svg>
        <div id="sparkGuide" class="spark-guide"></div>
        <div id="sparkHoverDec" class="spark-hover-dot dec"></div>
        <div id="sparkHoverPp" class="spark-hover-dot pp"></div>
        <div id="sparkLiveNode" class="spark-live-node"><span class="ring"></span><span class="core"></span></div>
        <div id="sparkTooltip" class="spark-tip"></div>
      </div>
    </div>

    <div class="card">
      <div class="section-title">
        <span id="claimsTitle">Verified RTX 5090 Claims vs Live Session</span>
        <span class="tag">EXACT SPEC TVD=0</span>
      </div>
      <div class="claims">
        <div class="claim">
          <div id="clNameDecode" class="c-name">Uncached Spec Decode (1K)</div>
          <div id="clRefDecode" class="c-ref">1,058–1,213 · 1,464 peak</div>
          <div id="clDecode" class="c-live">Live peak: —</div>
        </div>
        <div class="claim">
          <div id="clNamePrefill" class="c-name">Cold Prefill (64K / 1M)</div>
          <div id="clRefPrefill" class="c-ref">63.6K / 53.5K pp/s</div>
          <div id="clPrefill" class="c-live">Live peak: —</div>
        </div>
        <div class="claim">
          <div id="clNameMsr" class="c-name">Round Time (1K / 64K / 1M)</div>
          <div id="clRefMsr" class="c-ref">4.38 / 4.75 / 4.76 ms/r</div>
          <div id="clMsr" class="c-live">Last round: —</div>
        </div>
        <div class="claim">
          <div id="clNameTtft" class="c-name">Warm Prefix TTFT</div>
          <div id="clRefTtft" class="c-ref">4.3 – 7.3 ms</div>
          <div id="clTtft" class="c-live">Best warm: —</div>
        </div>
      </div>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <div class="section-title">
        <span>Live Prompt &amp; One-Click Claims Verifier</span>
        <span id="runState" style="font-size:11px;color:var(--muted);">Ready</span>
      </div>
      <div class="preset-bar">
        <span class="preset-lbl">Presets:</span>
        <button type="button" class="preset-pill active" data-preset="math" onclick="applyPreset('math')">Math Recurrence</button>
        <button type="button" class="preset-pill" data-preset="gpqa" onclick="applyPreset('gpqa')">GPQA Physics</button>
        <button type="button" id="pillSam" class="preset-pill" data-preset="sam" onclick="applyPreset('sam')">Code Refactor (SAM)</button>
        <button type="button" class="preset-pill" data-preset="needle" onclick="applyPreset('needle')">Needle Haystack</button>
        <span id="promptMeta" class="preset-meta"></span>
      </div>
      <div class="preset-bar" style="margin-top:-2px;">
        <span class="preset-lbl">Target Ctx:</span>
        <button type="button" class="preset-pill ctx-pill active" data-ctx="1" onclick="applyTargetCtx(1)">1K</button>
        <button type="button" class="preset-pill ctx-pill" data-ctx="8" onclick="applyTargetCtx(8)">8K</button>
        <button type="button" class="preset-pill ctx-pill" data-ctx="32" onclick="applyTargetCtx(32)">32K</button>
        <button type="button" class="preset-pill ctx-pill" data-ctx="64" onclick="applyTargetCtx(64)">64K</button>
        <button type="button" class="preset-pill ctx-pill" data-ctx="128" onclick="applyTargetCtx(128)">128K</button>
        <button type="button" class="preset-pill ctx-pill" data-ctx="256" onclick="applyTargetCtx(256)">256K</button>
      </div>
      <textarea id="promptBox" oninput="updatePromptMeta()">Derive the closed-form solution for the recurrence a_n = 5*a_{n-1} - 6*a_{n-2} + 2^n with a_0 = 1, a_1 = 4, and verify a_4.</textarea>
      <div class="console-controls">
        <button id="btnSend" class="primary" onclick="runPrompt(0.0)">Stream (T=0)</button>
        <button id="btnSendDef" onclick="runPrompt(0.7)">Stream (T=0.7)</button>
        <button id="btnSendStoch" onclick="runPrompt(1.0)">Stream (T=1.0)</button>
        <button id="btnWarm" onclick="runWarmTest()">Verify Warm TTFT (2x)</button>
        <button id="btnBatchBurst" onclick="runBatchBurst(4)" title="Fire 4 concurrent coding prompts to measure continuous batching aggregate tok/s">Batch Burst (4x)</button>
        <button onclick="document.getElementById('outBox').textContent=''">Clear Output</button>
      </div>
      <div id="outBox" class="out-box">Click "Stream Prompt" or "Run Fast Benchmark" to verify live telemetry in real time.</div>
    </div>

    <div class="card">
      <div class="section-title">
        <span>Recent Completed Requests</span>
        <span id="reqCount" style="font-size:11px;color:var(--muted);">0 total</span>
      </div>
      <div style="overflow-x:auto; max-height: 315px; overflow-y: auto;">
        <table>
          <thead>
            <tr><th>#</th><th>Prompt</th><th>Cache</th><th>PP / Warm</th><th>Dec (t/s)</th><th>ms/r</th><th>emit/r</th></tr>
          </thead>
          <tbody id="histBody">
            <tr><td colspan="7" style="color:var(--muted);text-align:center;padding:18px;">No requests yet</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<!-- Branded Share Perf Modal -->
<div id="shareModal" class="modal-backdrop" onclick="if(event.target===this) closeShareModal()">
  <div class="modal-card">
    <div class="modal-hdr">
      <div class="modal-title">Phylotic Verified Performance Card (1200×630)</div>
      <button class="ghost" onclick="closeShareModal()">Close</button>
    </div>
    <div class="canvas-frame">
      <canvas id="shareCanvas" width="1200" height="630"></canvas>
    </div>
    <textarea id="shareTextPreview" class="share-text-preview" readonly></textarea>
    <div class="modal-actions">
      <button id="btnCopyShare" onclick="copyShareText()">Copy Share Text</button>
      <button id="btnDownloadPng" class="emerald" onclick="downloadSharePng()">Download PNG</button>
    </div>
  </div>
</div>
)PHYLOTIC_P1";

static constexpr const char* kPhyloticDashboardHtmlPart2 = R"PHYLOTIC_P2(<script>
const $ = id => document.getElementById(id);
// Support both direct root serving (http://host:port/ or /dashboard) and
// subpath reverse proxies such as llama-swap (/upstream/<lane>/).
const API_BASE = (() => {
  let p = (window.location.pathname || '/').replace(/\/dashboard\/?$/, '/');
  if (!p.endsWith('/')) p += '/';
  return p;
})();
const apiUrl = path => API_BASE + String(path).replace(/^\/+/, '');
let busy = false;
let switchingModel = false;
let benchRunning = false;
let currentModelId = 'Qwen4-35B-A3B-MDD';
let currentModelFamily = 'qwen4';
let currentCaps = { supports_sam: true, supports_drafter: true, supports_k4v4: true, supports_thinking: true, max_ctx: 524288 };
let lastTelemetry = null;
let catalogModels = [];
let activeCatalogKey = '';
let verifiedBench = null;
let activePreset = 'math';
let activeTargetCtxK = 1;
let sparkPts = [];
let lastMouseX = null;

const FAMILY_CLAIMS = {
  qwen4: {
    title: 'Qwen4-35B-A3B-MDD · RTX 5090 v4 Claims vs Live',
    decodeName: 'DMTP Decode / c=64 Batch', decodeRef: '1,021–1,462 · c=64 4,991',
    ppName: 'Cold Prefill (64K / 512K / 2M)', ppRef: '68.7K / 62.4K / 37.2K pp/s',
    msrName: 'Round Time (1K / 512K / 2M)', msrRef: '4.84 / 4.69 / 5.59 ms/r',
    ttftName: 'Warm TTFT (64K 2T / 2M MT)', ttftRef: '31.2 ms / 111.5 ms (2.09M)',
    draftLabel: '5L DMTP'
  },
  'muse-glimmer': {
    title: 'Muse-Glimmer-1.5-30B · RTX 5090 v4 Claims vs Live',
    decodeName: 'Tree-DFlash2 / c=64 Batch', decodeRef: '373–2,600 SAM · c=64 3,026',
    ppName: 'Cold Prefill (16K / 64K K8V8)', ppRef: '18.4K / 15.0K pp/s',
    msrName: 'Round Time (64K / 1M NVFP4)', msrRef: '14.3 / 27.5 ms/r',
    ttftName: 'Warm TTFT (64K 2T / 1M MT)', ttftRef: '17.3 ms / 720 ms (21.2G)',
    draftLabel: 'Tree-DFlash2'
  },
  'mistral5-nano': {
    title: 'Mistral-5-Nano-95B-A7B · RTX 5090 v4 Claims vs Live',
    decodeName: 'EXL3 + DFlash2 / c=16 Batch', decodeRef: '678–852 · c=16 2,966',
    ppName: 'Cold Prefill (16K / 64K / 1M)', ppRef: '21.9K / 21.2K / 5.5K pp/s',
    msrName: 'Round Time (1K / 512K / 1M)', msrRef: '4.02 / 4.71 / 6.00 ms/r',
    ttftName: 'Warm TTFT (16K 2T / 1M MT)', ttftRef: '10.5 ms / 225.9 ms (1M)',
    draftLabel: 'Tree-DFlash2'
  },
  'flash-next': {
    title: 'Qwen3.8-Flash-Next-125B · RTX 5090 v4 Claims vs Live',
    decodeName: 'EXL3 + DFlash2 / c=64 Batch', decodeRef: '415–1,069 SAM · c=64 2,159',
    ppName: 'Cold Prefill (16K / 64K / 256K)', ppRef: '15.1K / 15.5K / 14.0K pp/s',
    msrName: 'Round Time (1K / 64K / 256K)', msrRef: '9.49 / 9.85 / 11.26 ms/r',
    ttftName: 'Warm TTFT (64K 2T / 256K MT)', ttftRef: '13.8 ms / 79.0 ms (100% hit)',
    draftLabel: 'Tree-DFlash2'
  }
};

function medianOf(arr) {
  const vals = (arr || []).filter(v => isFinite(v) && v > 0).sort((a, b) => a - b);
  if (!vals.length) return 0;
  const mid = Math.floor(vals.length / 2);
  return vals.length % 2 === 1 ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
}

function fmtNum(v, d=1) {
  return (v == null || isNaN(v)) ? '—' : Number(v).toLocaleString(undefined, {minimumFractionDigits:d, maximumFractionDigits:d});
}

function fmtK(n) {
  const v = Number(n || 0);
  if (!isFinite(v) || v <= 0) return '0';
  if (v >= 1000000) return (v / 1000000).toFixed(v % 1000000 === 0 ? 0 : 2).replace(/\.00$/, '') + 'M';
  if (v >= 200000) return Math.round(v / 1000) + 'K';
  if (v >= 1000) return (v / 1000).toFixed(1).replace(/\.0$/, '') + 'K';
  return String(Math.round(v));
}

function invalidateVerifiedBench() {
  verifiedBench = null;
  updateShareButtonState();
}

function updateShareButtonState() {
  const btn = $('btnSharePerf');
  const ready = !!(verifiedBench && verifiedBench.model_id === currentModelId && !switchingModel && !benchRunning);
  btn.disabled = !ready;
  btn.title = ready
    ? 'Open branded 1200x630 Phylotic Performance Card (PNG + Share Text)'
    : 'Run Fast Benchmark first';
}

function updateActionLockState() {
  const locked = busy || switchingModel || benchRunning;
  $('btnSend').disabled = $('btnSendDef').disabled = $('btnSendStoch').disabled = $('btnWarm').disabled = $('btnBatchBurst').disabled = locked;
  $('btnFastBench').disabled = locked;
  $('btnClearMetrics').disabled = switchingModel || benchRunning;
  $('modelSelect').disabled = locked || catalogModels.length === 0;
  $('kvModeSelect').disabled = locked || catalogModels.length === 0;
  onModelSelectChange();
  updateShareButtonState();
}

function applyModelCapabilities(family, caps) {
  currentModelFamily = family || 'qwen4';
  if (caps) currentCaps = Object.assign({}, currentCaps, caps);
  const fc = FAMILY_CLAIMS[currentModelFamily] || FAMILY_CLAIMS.qwen4;
  $('claimsTitle').textContent = fc.title;
  $('clNameDecode').textContent = fc.decodeName;
  $('clRefDecode').textContent = fc.decodeRef;
  $('clNamePrefill').textContent = fc.ppName;
  $('clRefPrefill').textContent = fc.ppRef;
  $('clNameMsr').textContent = fc.msrName;
  $('clRefMsr').textContent = fc.msrRef;
  $('clNameTtft').textContent = fc.ttftName;
  $('clRefTtft').textContent = fc.ttftRef;

  const pillSam = $('pillSam');
  if (currentCaps.supports_sam === false) {
    pillSam.textContent = 'Code Refactor';
    pillSam.title = 'SAM K=63 not active on this model; runs standard code refactor';
  } else {
    pillSam.textContent = 'Code Refactor (SAM)';
    pillSam.title = 'Exercises SAM K=63 verbatim code-edit speculation';
  }

  const maxCtx = Number(currentCaps.max_ctx || 0);
  document.querySelectorAll('.ctx-pill[data-ctx]').forEach(btn => {
    const k = Number(btn.dataset.ctx);
    const fits = (maxCtx <= 0) || (k * 1024 <= maxCtx);
    btn.disabled = !fits;
    btn.title = fits ? `Target ~${k}K context` : `Exceeds active max_ctx (${maxCtx.toLocaleString()})`;
  });
  if (maxCtx > 0 && activeTargetCtxK * 1024 > maxCtx) {
    activeTargetCtxK = 1;
    renderPromptSelection();
  }
}

const PRESETS = {
  math: () => 'Derive the closed-form solution for the recurrence a_n = 5*a_{n-1} - 6*a_{n-2} + 2^n with a_0 = 1, a_1 = 4, and verify a_4.',
  gpqa: () =>
    'A spin-1/2 particle is prepared in the |+x> eigenstate of S_x and placed in a uniform magnetic field B = B_0 z_hat for time t, ' +
    'with Larmor frequency omega_0 = gamma * B_0. Derive the exact probability P(-y; t) of measuring S_y = -hbar/2 at time t, ' +
    'evaluate the earliest positive time t* at which P(-y; t*) = 1, and briefly explain the geometric precession on the Bloch sphere.',
  sam: () => [
    'Refactor and extend the C++20 `RingTelemetryBuffer` below. Keep all existing public method signatures, struct fields, and comments intact, ' +
    'add thread safety with `std::mutex`, and implement `double percentile(double p) const` (0.0 <= p <= 1.0) over `decode_tps`. Output the complete updated code.',
    '',
    '```cpp',
    '#pragma once',
    '#include <algorithm>',
    '#include <cstddef>',
    '#include <cstdint>',
    '#include <vector>',
    '',
    'struct TelemetrySample {',
    '    uint64_t request_id = 0;',
    '    int prompt_tokens = 0;',
    '    int cached_tokens = 0;',
    '    double prefill_ms = 0.0;',
    '    double decode_tps = 0.0;',
    '    double ms_per_round = 0.0;',
    '};',
    '',
    'class RingTelemetryBuffer {',
    'public:',
    '    explicit RingTelemetryBuffer(std::size_t capacity = 64)',
    '        : cap_(capacity > 0 ? capacity : 1) {',
    '        buf_.reserve(cap_);',
    '    }',
    '',
    '    void push(const TelemetrySample& sample) {',
    '        if (buf_.size() < cap_) {',
    '            buf_.push_back(sample);',
    '        } else {',
    '            buf_[head_] = sample;',
    '            head_ = (head_ + 1) % cap_;',
    '        }',
    '        ++total_pushed_;',
    '    }',
    '',
    '    std::size_t size() const { return buf_.size(); }',
    '    uint64_t total_pushed() const { return total_pushed_; }',
    '',
    '    double mean_decode_tps() const {',
    '        if (buf_.empty()) return 0.0;',
    '        double acc = 0.0;',
    '        for (const auto& s : buf_) acc += s.decode_tps;',
    '        return acc / static_cast<double>(buf_.size());',
    '    }',
    '',
    '    double peak_decode_tps() const {',
    '        double peak = 0.0;',
    '        for (const auto& s : buf_) {',
    '            if (s.decode_tps > peak) peak = s.decode_tps;',
    '        }',
    '        return peak;',
    '    }',
    '',
    '    void clear() {',
    '        buf_.clear();',
    '        head_ = 0;',
    '    }',
    '',
    'private:',
    '    std::size_t cap_;',
    '    std::size_t head_ = 0;',
    '    uint64_t total_pushed_ = 0;',
    '    std::vector<TelemetrySample> buf_;',
    '};',
    '```'
  ].join('\n'),
  needle: () => ''
};

function buildSyntheticCodeContext(targetToks, embedNeedle = false, runNonce = '') {
  const totalMods = Math.max(1, Math.round(targetToks / 340));
  const needleMod = Math.floor(totalMods * 0.62);
  const ops = ['rmsnorm_q8', 'rope_interleaved', 'gdn_state_scan', 'qsa_flash_tile', 'moe_nvfp4_gemv', 'kv_quant_pack'];
  const chunks = [];
  if (runNonce) chunks.push(`// bench_session_nonce: ${runNonce}\n`);
  for (let i = 0; i < totalMods; i++) {
    const id = String(i).padStart(3, '0');
    const op = ops[i % ops.length];
    const cta = 128 + ((i * 32) % 256);
    const tileM = 16 + ((i * 8) % 64);
    const tileK = 64 + ((i * 16) % 128);
    const smem = 8192 + ((i * 512) % 32768);
    const scale = (0.015625 + ((i * 7) % 19) * 0.00125).toFixed(6);
    const seed = ((i * 2654435761) >>> 0).toString(16).padStart(8, '0');
    const needleLine = (embedNeedle && i === needleMod)
      ? '    // IMPORTANT_SECRET_PASSCODE: PHYLOTIC-MDD-7913\n'
      : `    // dispatch_signature: 0x${seed} | tile_cfg=${tileM}x${tileK} | smem=${smem}B\n`;
    chunks.push(
      `// Module ${id}: synthetic Blackwell sm_120a ${op} kernel stage\n` +
      `namespace phylotic_synth::mod_${id} {\n` +
      `struct StageConfig_${id} {\n` +
      `    static constexpr int kThreads = ${cta};\n` +
      `    static constexpr int kTileM = ${tileM};\n` +
      `    static constexpr int kTileK = ${tileK};\n` +
      `    static constexpr int kSharedBytes = ${smem};\n` +
      `    static constexpr float kInvScale = ${scale}f;\n` +
      `};\n` +
      `__global__ void launch_${op}_${id}(const float* __restrict__ src, float* __restrict__ dst, const uint32_t* __restrict__ idx, int n_elems) {\n` +
      needleLine +
      `    extern __shared__ float smem_tile[];\n` +
      `    const int tid = threadIdx.x;\n` +
      `    const int gid = blockIdx.x * StageConfig_${id}::kThreads + tid;\n` +
      `    if (gid >= n_elems) return;\n` +
      `    float acc = src[gid] * StageConfig_${id}::kInvScale;\n` +
      `    const uint32_t lane_tag = idx[gid & 255] ^ 0x${seed}u;\n` +
      `    smem_tile[tid & 127] = acc + static_cast<float>(lane_tag & 31u) * 0.0001f;\n` +
      `    __syncthreads();\n` +
      `    dst[gid] = smem_tile[(tid + ${tileM}) & 127] * 0.99609375f + acc * 0.00390625f;\n` +
      `}\n` +
      `} // namespace phylotic_synth::mod_${id}\n\n`
    );
  }
  return chunks.join('');
}

function buildPresetPrompt(name, ctxK) {
  const targetToks = ctxK * 1024;
  if (name === 'needle') {
    const padToks = Math.max(2048, targetToks - 180);
    return (
      'Read the synthetic CUDA/C++ Blackwell tensor-kernel codebase below carefully.\n' +
      'Task: (1) Locate and quote the exact IMPORTANT_SECRET_PASSCODE hidden inside one of the kernel modules, and ' +
      '(2) give a crisp 3-sentence architectural summary of the synthetic kernel library.\n\n' +
      buildSyntheticCodeContext(padToks, true) +
      '\n// === END OF CODEBASE ===\n' +
      'Now answer both parts concisely: quote the exact IMPORTANT_SECRET_PASSCODE verbatim and provide a 3-sentence architectural summary.'
    );
  }
  const base = PRESETS[name]();
  if (ctxK <= 1) return base;
  const baseEstTok = Math.ceil(base.length / 3.15);
  const padToks = Math.max(1024, targetToks - baseEstTok - 120);
  const intro = (name === 'sam')
    ? `Reference repository context (${ctxK}K target window — read for style/conventions, then complete the C++20 refactor task at the bottom):\n\n`
    : `Background engineering reference (${ctxK}K context depth benchmark — skim as context, then solve the standalone question at the end):\n\n`;
  return intro + buildSyntheticCodeContext(padToks, false) + '\n// === END OF REFERENCE CONTEXT ===\n\n' + base;
}

function updatePromptMeta() {
  const txt = $('promptBox').value || '';
  const chars = txt.length;
  const estTok = Math.max(1, Math.round(chars / 3.15));
  $('promptMeta').textContent = `${fmtK(chars)} chars · ~${fmtK(estTok)} tok`;
}

function renderPromptSelection() {
  $('promptBox').value = buildPresetPrompt(activePreset, activeTargetCtxK);
  document.querySelectorAll('.preset-pill[data-preset]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.preset === activePreset);
  });
  document.querySelectorAll('.ctx-pill[data-ctx]').forEach(btn => {
    btn.classList.toggle('active', Number(btn.dataset.ctx) === activeTargetCtxK);
  });
  updatePromptMeta();
}

function applyPreset(name) {
  if (!PRESETS[name]) return;
  activePreset = name;
  if (name === 'needle' && activeTargetCtxK < 8) {
    const maxCtx = Number(currentCaps.max_ctx || 65536);
    activeTargetCtxK = maxCtx >= 65536 ? 64 : (maxCtx >= 32768 ? 32 : 8);
  }
  renderPromptSelection();
}

function applyTargetCtx(ctxK) {
  activeTargetCtxK = Number(ctxK) || 1;
  renderPromptSelection();
}

function renderSparkHover(mouseX) {
  const guide = $('sparkGuide');
  const dotDec = $('sparkHoverDec');
  const dotPp = $('sparkHoverPp');
  const tip = $('sparkTooltip');
  if (mouseX == null || !sparkPts.length) {
    guide.style.display = dotDec.style.display = dotPp.style.display = tip.style.display = 'none';
    return;
  }
  let best = sparkPts[0];
  let bestDist = Math.abs(best.x - mouseX);
  for (let i = 1; i < sparkPts.length; i++) {
    const dist = Math.abs(sparkPts[i].x - mouseX);
    if (dist < bestDist) { bestDist = dist; best = sparkPts[i]; }
  }
  const w = 600, h = 125;
  const xPct = (best.x / w) * 100;
  guide.style.left = `${xPct.toFixed(2)}%`;
  guide.style.display = 'block';

  if (best.yDec != null) {
    dotDec.style.left = `${xPct.toFixed(2)}%`;
    dotDec.style.top = `${((best.yDec / h) * 100).toFixed(2)}%`;
    dotDec.style.display = 'block';
  } else dotDec.style.display = 'none';

  if (best.yPp != null) {
    dotPp.style.left = `${xPct.toFixed(2)}%`;
    dotPp.style.top = `${((best.yPp / h) * 100).toFixed(2)}%`;
    dotPp.style.display = 'block';
  } else dotPp.style.display = 'none';

  if (best.isLive) {
    const pN = best.prompt_n || 0;
    const cPct = pN > 0 ? Math.round(100 * Math.min(pN, best.cache_n || 0) / pN) : 0;
    const ctxPart = pN > 0 ? `${fmtK(pN)} prompt · ${cPct}% cache · ` : '';
    tip.innerHTML = `<span class="tip-live">LIVE</span> · ${ctxPart}${fmtNum(best.live_tps, 1)} tok/s · ${(best.live_tokens || 0).toLocaleString()} tok`;
  } else {
    const r = best.row;
    const pN = r.prompt_n || 0;
    const cN = r.cache_n || 0;
    const cPct = pN > 0 ? Math.round(100 * Math.min(pN, cN) / pN) : 0;
    const isFullHit = cN > 0 && cN >= pN && (r.prompt_ms || 0) > 0;
    const ppStr = isFullHit
      ? `CACHE ${fmtNum(r.prompt_ms, 1)}ms`
      : ((r.prompt_per_second || 0) > 0 ? `${fmtNum(r.prompt_per_second, 0)} pp/s` : '—');
    const msrStr = (r.ms_per_round || 0) > 0 ? `${fmtNum(r.ms_per_round, 2)} ms/r` : '—';
    const samPart = (r.sam_rounds || 0) > 0 ? ` · <span class="tip-sam">SAM ${r.sam_rounds}r</span>` : '';
    tip.innerHTML = `#${r.id} · ${fmtK(pN)} · ${cPct}% cache · ${ppStr} · ${fmtNum(r.predicted_per_second, 1)} tok/s · ${msrStr}${samPart}`;
  }

  tip.style.display = 'block';
  const anchorY = best.yDec != null ? best.yDec : (best.yPp != null ? best.yPp : 40);
  const topPx = Math.max(4, Math.min(86, anchorY - 30));
  tip.style.top = `${topPx.toFixed(0)}px`;
  if (best.x > w * 0.56) {
    tip.style.left = 'auto';
    tip.style.right = `${Math.max(1, 100 - xPct + 1.5).toFixed(2)}%`;
  } else {
    tip.style.right = 'auto';
    tip.style.left = `${Math.min(72, xPct + 1.5).toFixed(2)}%`;
  }
}

function drawSpark(hist, d) {
  const rows = (hist || []).filter(r => (r.predicted_per_second || 0) > 0 || (r.prompt_per_second || 0) > 0);
  const hasLive = !!(d && d.active_generation && (d.live_tps || 0) > 0);
  const totalN = rows.length + (hasLive ? 1 : 0);
  if (!totalN) {
    sparkPts = [];
    $('sparkLine').setAttribute('d', '');
    $('sparkArea').setAttribute('d', '');
    $('sparkPpLine').setAttribute('d', '');
    $('sparkPpArea').setAttribute('d', '');
    $('sparkLiveTail').setAttribute('d', '');
    $('sparkLiveNode').style.display = 'none';
    $('sparkMeta').textContent = 'Waiting for requests...';
    $('sparkAxis').textContent = '';
    renderSparkHover(null);
    return;
  }

  const decVals = rows.map(r => r.predicted_per_second || 0);
  const ppVals  = rows.map(r => r.prompt_per_second || 0);
  const liveTps = hasLive ? Number(d.live_tps || 0) : 0;
  const maxDec = Math.max(200, ...decVals, liveTps) * 1.12;
  const posPp  = ppVals.filter(v => v > 0);
  const maxPp  = Math.max(1000, ...posPp);
  const logMin = Math.log10(100);
  const logMax = Math.max(logMin + 1, Math.log10(maxPp * 1.15));

  const w = 600, h = 125, padL = 8, padR = 14, padT = 10, padB = 10;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const xAt = idx => totalN === 1 ? (w - padR) : (padL + (idx / (totalN - 1)) * pw);
  const yDecAt = v => padT + ph - (Math.max(0, v) / maxDec) * ph;
  const yPpAt = v => {
    const lv = v > 100 ? Math.log10(v) : logMin;
    const norm = Math.max(0, Math.min(1, (lv - logMin) / (logMax - logMin)));
    return padT + ph - norm * ph;
  };

  const decPts = [], ppPts = [], pts = [];
  rows.forEach((r, i) => {
    const x = xAt(i);
    const yDec = yDecAt(r.predicted_per_second || 0);
    decPts.push([x, yDec]);
    let yPp = null;
    if ((r.prompt_per_second || 0) > 0) {
      yPp = yPpAt(r.prompt_per_second);
      ppPts.push([x, yPp]);
    }
    pts.push({ x, yDec, yPp, isLive: false, row: r });
  });

  if (decPts.length >= 2) {
    const decLine = 'M ' + decPts.map(p => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' L ');
    const decArea = decLine + ` L ${decPts[decPts.length - 1][0].toFixed(1)} ${(h - padB).toFixed(1)} L ${decPts[0][0].toFixed(1)} ${(h - padB).toFixed(1)} Z`;
    $('sparkLine').setAttribute('d', decLine);
    $('sparkArea').setAttribute('d', decArea);
  } else if (decPts.length === 1 && !hasLive) {
    const p = decPts[0];
    $('sparkLine').setAttribute('d', `M ${(p[0] - 12).toFixed(1)} ${p[1].toFixed(1)} L ${p[0].toFixed(1)} ${p[1].toFixed(1)}`);
    $('sparkArea').setAttribute('d', '');
  } else {
    $('sparkLine').setAttribute('d', '');
    $('sparkArea').setAttribute('d', '');
  }

  if (ppPts.length >= 2) {
    const ppLine = 'M ' + ppPts.map(p => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' L ');
    const ppArea = ppLine + ` L ${ppPts[ppPts.length - 1][0].toFixed(1)} ${(h - padB).toFixed(1)} L ${ppPts[0][0].toFixed(1)} ${(h - padB).toFixed(1)} Z`;
    $('sparkPpLine').setAttribute('d', ppLine);
    $('sparkPpArea').setAttribute('d', ppArea);
  } else {
    $('sparkPpLine').setAttribute('d', '');
    $('sparkPpArea').setAttribute('d', '');
  }

  const liveNode = $('sparkLiveNode');
  if (hasLive) {
    const lx = xAt(rows.length);
    const ly = yDecAt(liveTps);
    const tailD = decPts.length
      ? `M ${decPts[decPts.length - 1][0].toFixed(1)} ${decPts[decPts.length - 1][1].toFixed(1)} L ${lx.toFixed(1)} ${ly.toFixed(1)}`
      : `M ${padL.toFixed(1)} ${ly.toFixed(1)} L ${lx.toFixed(1)} ${ly.toFixed(1)}`;
    $('sparkLiveTail').setAttribute('d', tailD);
    liveNode.style.left = `${((lx / w) * 100).toFixed(2)}%`;
    liveNode.style.top = `${((ly / h) * 100).toFixed(2)}%`;
    liveNode.style.display = 'block';
    pts.push({
      x: lx, yDec: ly, yPp: null, isLive: true,
      live_tps: liveTps, live_tokens: d.live_tokens || 0,
      prompt_n: d.live_prompt_n || 0, cache_n: d.live_cache_n || 0
    });
  } else {
    $('sparkLiveTail').setAttribute('d', '');
    liveNode.style.display = 'none';
  }

  sparkPts = pts;
  if (lastMouseX != null) renderSparkHover(lastMouseX);

  const posDec = decVals.filter(v => v > 0);
  const avgDec = posDec.length ? posDec.reduce((a, b) => a + b, 0) / posDec.length : 0;
  const peakDec = Math.max(0, ...decVals, liveTps);
  $('sparkMeta').textContent = hasLive
    ? `LIVE ${fmtNum(liveTps, 1)} t/s · ${rows.length} reqs · Peak ${fmtNum(peakDec, 1)}`
    : `Last ${rows.length} reqs · Dec ${fmtNum(avgDec, 1)} avg / ${fmtNum(peakDec, 1)} peak`;
  $('sparkAxis').textContent = posPp.length ? `Peak Cold PP: ${fmtNum(Math.max(...posPp), 0)} pp/s` : 'Peak Cold PP: —';
}

function updateSpecRibbon(lt) {
  const fc = FAMILY_CLAIMS[currentModelFamily] || FAMILY_CLAIMS.qwen4;
  const draftLbl = fc.draftLabel || 'Drafter';
  const samR  = Math.max(0, Number(lt?.sam_rounds || 0));
  const t1R   = Math.max(0, Number(lt?.t1_tail_rounds || 0));
  const rawDraft = Math.max(0, Number(lt?.dmtp_rounds || 0));
  const totalSpec = Math.max(0, Number(lt?.spec_rounds || lt?.draft_rounds || 0));
  const dmtpR = rawDraft > 0 ? rawDraft : Math.max(0, totalSpec - samR - t1R);
  const total = dmtpR + samR + t1R;

  if (total > 0) {
    const pDmtp = (dmtpR / total) * 100;
    const pSam  = (samR / total) * 100;
    const pT1   = (t1R / total) * 100;
    $('segDmtp').style.width = `${dmtpR > 0 ? Math.max(4, pDmtp).toFixed(1) : 0}%`;
    $('segSam').style.width  = `${samR > 0 ? Math.max(6, pSam).toFixed(1) : 0}%`;
    $('segT1').style.width   = `${t1R > 0 ? Math.max(4, pT1).toFixed(1) : 0}%`;
    $('chipDmtp').textContent = `${draftLbl} ${Math.round(pDmtp)}% (${dmtpR})`;
    $('chipSam').textContent  = samR > 0 ? `SAM K=63 ${Math.round(pSam)}% (${samR})` : 'SAM K=63 0';
  } else {
    $('segDmtp').style.width = $('segSam').style.width = $('segT1').style.width = '0%';
    $('chipDmtp').textContent = `${draftLbl} 0`;
    $('chipSam').textContent  = 'SAM K=63 0';
  }

  const chipSam = $('chipSam');
  chipSam.classList.toggle('sam-hot', samR > 0);
  chipSam.classList.toggle('sam-idle', samR <= 0);
  chipSam.style.opacity = (currentCaps.supports_sam === false) ? '0.45' : '1';

  const chipT1 = $('chipT1');
  if (t1R > 0) {
    chipT1.style.display = 'inline-block';
    chipT1.textContent = `T1 ${t1R}`;
  } else {
    chipT1.style.display = 'none';
  }
}
)PHYLOTIC_P2";

static constexpr const char* kPhyloticDashboardHtmlPart3 = R"PHYLOTIC_P3(
async function loadModelCatalog() {
  try {
    const r = await fetch(apiUrl('/v1/models/catalog'));
    if (!r.ok) return;
    const data = await r.json();
    catalogModels = data.models || [];
    const sel = $('modelSelect');
    const prevVal = sel.value;
    sel.innerHTML = '';
    activeCatalogKey = '';
    for (const m of catalogModels) {
      const opt = document.createElement('option');
      opt.value = m.catalog_key || m.id;
      const sz = (m.file_size_gib || 0) > 0 ? ` · ${Number(m.file_size_gib).toFixed(1)} GiB` : '';
      const extras = [];
      if (m.drafter_paired) extras.push('Drafter');
      if (m.ple_paired) extras.push('PLE');
      const exStr = extras.length ? ` [${extras.join('+')}]` : '';
      const actTag = m.active ? ' ★' : '';
      opt.textContent = `${m.id} (${m.family})${sz}${exStr}${actTag}`;
      if (m.active) activeCatalogKey = opt.value;
      sel.appendChild(opt);
    }
    if (activeCatalogKey) sel.value = activeCatalogKey;
    else if (prevVal) sel.value = prevVal;
    onModelSelectChange();
  } catch (_) {}
}

function onModelSelectChange() {
  const sel = $('modelSelect');
  const chosen = sel.value || '';
  const kvOv = ($('kvModeSelect')?.value || '');
  const canSwitch = !busy && !switchingModel && !benchRunning && catalogModels.length > 0 && chosen !== '' && (chosen !== activeCatalogKey || kvOv !== '');
  $('btnSwitchModel').disabled = !canSwitch;
}

async function triggerModelSwitch() {
  const chosen = $('modelSelect').value;
  const kvOv = ($('kvModeSelect')?.value || '');
  if (!chosen || (chosen === activeCatalogKey && kvOv === '') || busy || switchingModel || benchRunning) return;
  switchingModel = true;
  invalidateVerifiedBench();
  updateActionLockState();

  const wrap = $('switchProgWrap');
  const fill = $('switchProgFill');
  const lbl = $('switchProgLabel');
  const pctEl = $('switchProgPct');
  fill.classList.remove('err');
  wrap.classList.add('visible');
  lbl.textContent = kvOv ? `Requesting switch (kv=${kvOv})...` : 'Requesting model switch...';
  fill.style.width = '8%';
  pctEl.textContent = '8%';

  try {
    const reqBody = { catalog_key: chosen };
    if (kvOv) reqBody.kv_mode = kvOv;
    const resp = await fetch(apiUrl('/v1/admin/switch-model'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(reqBody)
    });
    const j = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(j.error || `HTTP ${resp.status}`);
    }
    while (true) {
      await new Promise(res => setTimeout(res, 150));
      const sr = await fetch(apiUrl('/v1/admin/switch-status'));
      if (!sr.ok) continue;
      const st = await sr.json();
      const prog = Math.max(0, Math.min(100, Number(st.progress || 0)));
      const sec = ((Number(st.elapsed_ms || 0)) / 1000).toFixed(1);
      fill.style.width = `${prog}%`;
      pctEl.textContent = `${prog}% · ${sec}s`;
      lbl.textContent = `${(st.state || 'switching').toUpperCase()}: ${st.message || st.target_model_id || ''}`;
      if (st.state === 'ready') {
        lbl.textContent = `READY: ${st.active_model_id || chosen} (${sec}s)`;
        await loadModelCatalog();
        await pollTelemetry();
        setTimeout(() => { if (!switchingModel) wrap.classList.remove('visible'); }, 2400);
        break;
      }
      if (st.state === 'error') {
        fill.classList.add('err');
        lbl.textContent = `SWITCH ERROR: ${st.error || 'Unknown error'}`;
        break;
      }
    }
  } catch (e) {
    fill.classList.add('err');
    fill.style.width = '100%';
    lbl.textContent = `SWITCH ERROR: ${e.message || e}`;
    pctEl.textContent = 'ERR';
  } finally {
    switchingModel = false;
    updateActionLockState();
  }
}

async function resetTelemetryMetrics() {
  if (switchingModel || benchRunning) return;
  try {
    await fetch(apiUrl('/v1/telemetry/reset'), { method: 'POST' });
  } catch (_) {}
  invalidateVerifiedBench();
  $('kTps').textContent = '0.0';
  $('kTpsSub').textContent = 'Last: 0.0 t/s · Idle';
  $('kPp').textContent = '0';
  $('kPpSub').textContent = 'Last: — · Warm: —';
  $('kMsr').textContent = '—';
  $('kMsrSub').textContent = 'emit/r: — · rounds: 0';
  $('clDecode').textContent = 'Live peak: —';
  $('clPrefill').textContent = 'Live peak: —';
  $('clMsr').textContent = 'Last: —';
  $('clTtft').textContent = 'Best warm: —';
  $('reqCount').textContent = '0 total';
  $('histBody').innerHTML = '<tr><td colspan="7" style="color:var(--muted);text-align:center;padding:18px;">No requests yet</td></tr>';
  updateSpecRibbon({});
  drawSpark([], null);
  pollTelemetry();
}

async function pollTelemetry() {
  try {
    const r = await fetch(apiUrl('/v1/telemetry'));
    if (!r.ok) return;
    const d = await r.json();
    lastTelemetry = d;
    const modelName = d.model_id || 'Qwen4-35B-A3B-MDD';
    if (modelName !== currentModelId) {
      currentModelId = modelName;
      invalidateVerifiedBench();
      loadModelCatalog();
    }
    applyModelCapabilities(d.model_family || currentModelFamily, d.capabilities || { max_ctx: d.max_ctx });

    const gpuStr = d.gpu_name
      ? (d.vram_gib > 0 ? `${d.gpu_name} (${Number(d.vram_gib).toFixed(0)}G)` : d.gpu_name)
      : 'RTX 5090 sm_120a';
    $('pGpu').textContent = gpuStr;
    $('pModel').textContent = modelName;
    $('pDrafter').textContent = d.drafter_mode || (d.drafter_b ? `DMTP B=${d.drafter_b}` : 'Plain T=1');
    $('pKv').textContent = d.kv_mode || 'K8V8';
    $('pLoop').textContent = 'L' + (d.loop_depth ?? 1);
    $('pMaxCtx').textContent = d.max_ctx ? Number(d.max_ctx).toLocaleString() : '—';

    const dot = $('statusDot');
    dot.classList.toggle('switching', !!d.switching);
    dot.classList.toggle('busy', !d.switching && !!d.active_generation);

    const lt = d.last_timings || {};
    const hist = d.history || [];

    const medDec = (d.median_decode_tps || 0) > 0
      ? Number(d.median_decode_tps)
      : medianOf(hist.map(h => h.predicted_per_second || 0));
    const lastDec = lt.predicted_per_second || 0;
    if (d.active_generation) {
      $('kTpsLabel').textContent = 'Live Decode (tok/s)';
      $('kTps').textContent = fmtNum(d.live_tps || 0, 1);
      $('kTpsSub').textContent = `Med: ${fmtNum(medDec, 1)} t/s · Streaming (${(d.live_tokens || 0).toLocaleString()} tok)`;
    } else {
      $('kTpsLabel').textContent = 'Median Decode (tok/s)';
      $('kTps').textContent = fmtNum(medDec > 0 ? medDec : lastDec, 1);
      $('kTpsSub').textContent = `Last: ${fmtNum(lastDec, 1)} t/s · Idle`;
    }

    const lastPp = lt.prompt_per_second || 0;
    const lastCache = lt.cache_n || 0;
    const lastPromptN = lt.prompt_n || 0;
    const lastPromptMs = lt.prompt_ms || 0;
    const lastCachePct = (lastPromptN > 0 && lastCache > 0) ? Math.min(100, (100 * lastCache) / lastPromptN) : 0;
    const medPp = (d.median_prefill_tps || 0) > 0
      ? Number(d.median_prefill_tps)
      : medianOf(hist.map(h => h.prompt_per_second || 0));

    let maxHistCachePct = 0;
    for (const h of hist) {
      if ((h.prompt_n || 0) > 0 && (h.cache_n || 0) > 0) {
        const pct = Math.min(100, (100 * h.cache_n) / h.prompt_n);
        if (pct > maxHistCachePct) maxHistCachePct = pct;
      }
    }
    const bestCachePct = Math.max(Number(d.best_agentic_cache_pct || 0), maxHistCachePct);

    $('kPp').textContent = fmtNum(medPp > 0 ? medPp : lastPp, 0);
    const bestWarm = (d.best_warm_ttft_ms || 0) > 0 ? `${fmtNum(d.best_warm_ttft_ms, 1)} ms` : '—';
    let lastPpNote = '—';
    if (lastCache > 0 && lastCache >= lastPromptN && lastPromptMs > 0) {
      lastPpNote = `CACHE ${fmtNum(lastPromptMs, 1)}ms`;
    } else if (lastPp > 0 && lastCache > 0) {
      lastPpNote = `${fmtNum(lastPp, 0)} pp/s (${Math.round(lastCachePct)}% · ${fmtNum(lastPromptMs, 0)}ms)`;
    } else if (lastPp > 0) {
      lastPpNote = `${fmtNum(lastPp, 0)} pp/s`;
    }
    $('kPpSub').textContent = `Last: ${lastPpNote} · Warm: ${bestWarm}`;

    const sr = lt.spec_rounds || ((lt.dmtp_rounds || 0) + (lt.sam_rounds || 0) + (lt.t1_tail_rounds || 0));
    const msr = (lt.ms_per_round || 0) > 0 ? lt.ms_per_round : (sr > 0 ? ((lt.decode_ms || 0) / sr) : 0);
    const emit = lt.spec_emit_per_round || 0;
    $('kMsr').textContent = msr > 0 ? `${fmtNum(msr, 2)} ms` : '—';
    $('kMsrSub').textContent = `emit/r: ${emit > 0 ? fmtNum(emit, 2) : '—'} · rounds: ${sr}`;
    updateSpecRibbon(lt);

    if ((d.vram_total_mib || 0) > 0) {
      const usedG = d.vram_used_mib / 1024;
      const totG = d.vram_total_mib / 1024;
      const pct = Math.min(100, (usedG / totG) * 100);
      $('kVram').textContent = `${usedG.toFixed(2)} / ${totG.toFixed(1)} GiB`;
      $('vramBar').style.width = `${pct.toFixed(1)}%`;
    }

    const liveActivePrompt = (d.active_generation && (d.live_prompt_n || 0) > 0)
      ? Number(d.live_prompt_n) : lastPromptN;
    const liveActiveCache = (d.active_generation && (d.live_prompt_n || 0) > 0)
      ? Number(d.live_cache_n || 0) : lastCache;
    const maxCtx = Number(d.max_ctx || 0);
    const ctxPct = (maxCtx > 0 && liveActivePrompt > 0) ? Math.min(100, (liveActivePrompt / maxCtx) * 100) : 0;
    const ctxCachePct = (liveActivePrompt > 0 && liveActiveCache > 0) ? Math.min(100, (liveActiveCache / liveActivePrompt) * 100) : 0;

    if (liveActivePrompt > 0 && maxCtx > 0) {
      $('kCtxText').textContent = `Ctx: ${fmtK(liveActivePrompt)} / ${fmtK(maxCtx)} (${Math.round(ctxPct)}%)`;
      $('ctxBar').style.width = `${ctxPct.toFixed(1)}%`;
      const cTag = $('kCtxCache');
      cTag.style.display = 'inline-block';
      if (ctxCachePct > 0) {
        cTag.textContent = `${Math.round(ctxCachePct)}% cached`;
        cTag.classList.remove('cold');
      } else {
        cTag.textContent = 'cold';
        cTag.classList.add('cold');
      }
    } else if (maxCtx > 0) {
      $('kCtxText').textContent = `Ctx: idle / ${fmtK(maxCtx)}`;
      $('ctxBar').style.width = '0%';
      $('kCtxCache').style.display = 'none';
    } else {
      $('kCtxText').textContent = 'Ctx: idle';
      $('ctxBar').style.width = '0%';
      $('kCtxCache').style.display = 'none';
    }
    $('kVramSub').textContent = `Session tokens: ${(d.total_tokens_generated || 0).toLocaleString()} · Reqs: ${d.total_requests || 0}`;

    $('clDecode').textContent = `Live peak: ${fmtNum(d.peak_decode_tps, 1)} t/s`;
    $('clPrefill').textContent = `Live peak: ${fmtNum(d.peak_prefill_tps, 0)} pp/s`;
    $('clMsr').textContent = msr > 0 ? `Last: ${fmtNum(msr, 2)} ms/r (${fmtNum(emit, 2)} emit/r)` : 'Last: —';
    $('clTtft').textContent = `Best warm: ${bestWarm}${bestCachePct > 0 ? ` · Cache ${Math.round(bestCachePct)}%` : ''}`;

    $('reqCount').textContent = `${d.total_requests || 0} total`;
    drawSpark(hist, d);
    if (hist.length) {
      $('histBody').innerHTML = hist.slice().reverse().slice(0, 14).map(h => {
        const pN = h.prompt_n || 0;
        const cN = h.cache_n || 0;
        const cPct = (pN > 0 && cN > 0) ? Math.min(100, Math.round((100 * cN) / pN)) : 0;
        const isWarmHit = cN > 0 && cN >= pN && (h.prompt_ms || 0) > 0;
        const isPartialHit = !isWarmHit && cN > 0 && (h.prompt_ms || 0) > 0;
        const ppCell = isWarmHit
          ? `<span class="pp-cache">CACHE ${fmtNum(h.prompt_ms, 1)}ms</span>`
          : (isPartialHit
            ? `${fmtNum(h.prompt_per_second, 0)} <span class="pp-partial">${cPct}%·${fmtNum(h.prompt_ms, 0)}ms</span>`
            : fmtNum(h.prompt_per_second, 0));
        const cacheCell = cN > 0 ? `${cN.toLocaleString()} <span class="muted-pct">(${cPct}%)</span>` : '0';
        const samBadge = (h.sam_rounds || 0) > 0
          ? `<span class="sam-mini" title="SAM K=63: ${h.sam_rounds}r · Draft: ${h.dmtp_rounds || 0}r">SAM</span>`
          : '';
        return `<tr>
          <td>#${h.id}</td>
          <td>${pN.toLocaleString()}</td>
          <td>${cacheCell}</td>
          <td>${ppCell}</td>
          <td style="color:var(--accent);font-weight:700;">${fmtNum(h.predicted_per_second, 1)}</td>
          <td>${(h.ms_per_round || 0) > 0 ? fmtNum(h.ms_per_round, 2) : '—'}</td>
          <td>${(h.spec_emit_per_round || 0) > 0 ? fmtNum(h.spec_emit_per_round, 2) : '—'}${samBadge}</td>
        </tr>`;
      }).join('');
    } else {
      $('histBody').innerHTML = '<tr><td colspan="7" style="color:var(--muted);text-align:center;padding:18px;">No requests yet</td></tr>';
    }
  } catch (_) {}
}

async function postChatJson(prompt, opts = {}) {
  const resp = await fetch(apiUrl('/v1/chat/completions'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: currentModelId || 'phylotic',
      messages: [{ role: 'user', content: prompt }],
      temperature: opts.temperature ?? 0.0,
      top_p: opts.top_p ?? 0.95,
      top_k: opts.top_k ?? 20,
      seed: opts.seed ?? 42,
      max_tokens: opts.max_tokens ?? 256,
      enable_thinking: opts.enable_thinking ?? false,
      stream: false
    })
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

async function runFastBenchmark() {
  if (busy || switchingModel || benchRunning) return;
  benchRunning = true;
  invalidateVerifiedBench();
  updateActionLockState();

  const wrap = $('benchProgWrap');
  const fill = $('benchProgFill');
  const lbl = $('benchProgLabel');
  const pct = $('benchProgPct');
  const box = $('outBox');
  fill.classList.remove('err');
  wrap.classList.add('visible');

  const runSam = currentCaps.supports_sam !== false;
  const totalSteps = runSam ? 5 : 4;
  const setStep = (idx, text) => {
    const p = Math.round((idx / totalSteps) * 100);
    fill.style.width = `${Math.max(8, p)}%`;
    pct.textContent = `${idx}/${totalSteps}`;
    lbl.textContent = text;
    $('runState').textContent = text;
  };

  const t0 = performance.now();
  const maxCtx = Number(currentCaps.max_ctx || lastTelemetry?.max_ctx || 32768);
  const ppTargetTok = maxCtx >= 16384 ? 8192 : Math.max(1024, Math.min(4096, Math.floor(maxCtx / 2)));
  const nonce = String(Date.now());
  const ppPrompt =
    `Analyze the Blackwell CUDA kernel module library below and summarize its architecture in 2 short sentences.\n\n` +
    buildSyntheticCodeContext(ppTargetTok, false, nonce) +
    `\nGive a 2-sentence technical summary.`;

  box.textContent = `=== Phylotic Standardized Fast Benchmark (${currentModelId}) ===\n`;
  try {
    setStep(1, `Step 1/${totalSteps}: Cold Prefill (~${fmtK(ppTargetTok)} tok)...`);
    const rCold = await postChatJson(ppPrompt, { max_tokens: 24, temperature: 0.0, seed: 42, enable_thinking: false });
    const tCold = rCold.timings || {};
    box.textContent += `[1/${totalSteps}] Cold Prefill (${tCold.prompt_n || ppTargetTok}t): ${fmtNum(tCold.prompt_per_second, 0)} pp/s (${fmtNum(tCold.prompt_ms, 1)} ms)\n`;

    setStep(2, `Step 2/${totalSteps}: Warm Prefix Cache TTFT...`);
    const rWarm = await postChatJson(ppPrompt, { max_tokens: 24, temperature: 0.0, seed: 42, enable_thinking: false });
    const tWarm = rWarm.timings || {};
    box.textContent += `[2/${totalSteps}] Warm Prefix TTFT: ${fmtNum(tWarm.prompt_ms, 2)} ms (cached ${tWarm.cache_n || 0}/${tWarm.prompt_n || 0} tok)\n`;

    setStep(3, `Step 3/${totalSteps}: Spec Decode Greedy (T=0.0)...`);
    const rT0 = await postChatJson(PRESETS.math(), { max_tokens: 256, temperature: 0.0, seed: 42, enable_thinking: true });
    const tT0 = rT0.timings || {};
    box.textContent += `[3/${totalSteps}] Spec Decode T=0.0: ${fmtNum(tT0.predicted_per_second, 1)} tok/s (${fmtNum(tT0.ms_per_round, 2)} ms/r · ${fmtNum(tT0.spec_emit_per_round, 2)} emit/r)\n`;

    setStep(4, `Step 4/${totalSteps}: Spec Decode Stoch (T=1.0)...`);
    const rT1 = await postChatJson(PRESETS.gpqa(), { max_tokens: 256, temperature: 1.0, seed: 101, enable_thinking: true });
    const tT1 = rT1.timings || {};
    box.textContent += `[4/${totalSteps}] Spec Decode T=1.0: ${fmtNum(tT1.predicted_per_second, 1)} tok/s (${fmtNum(tT1.ms_per_round, 2)} ms/r · ${fmtNum(tT1.spec_emit_per_round, 2)} emit/r)\n`;

    let tSam = null;
    if (runSam) {
      setStep(5, `Step 5/${totalSteps}: SAM Code-Edit Speculation...`);
      const rSam = await postChatJson(PRESETS.sam(), { max_tokens: 320, temperature: 0.0, seed: 42, enable_thinking: false });
      tSam = rSam.timings || {};
      box.textContent += `[5/${totalSteps}] SAM Code-Edit: ${fmtNum(tSam.predicted_per_second, 1)} tok/s (SAM ${tSam.sam_rounds || 0}r · ${fmtNum(tSam.spec_emit_per_round, 2)} emit/r)\n`;
    }

    const wallS = (performance.now() - t0) / 1000;
    await pollTelemetry();
    const hw = lastTelemetry || {};
    verifiedBench = {
      model_id: currentModelId,
      model_family: hw.model_family || currentModelFamily,
      quant_recipe: hw.quant_recipe || '',
      kv_mode: hw.kv_mode || '',
      drafter_mode: hw.drafter_mode || '',
      max_ctx: hw.max_ctx || maxCtx,
      gpu_name: hw.gpu_name || 'NVIDIA GPU',
      vram_gib: Number(hw.vram_gib || 0),
      cpu_name: hw.cpu_name || '',
      ram_gib: Number(hw.ram_gib || 0),
      cuda_version: hw.cuda_version || '',
      driver_version: hw.driver_version || '',
      hf_repo_url: hw.hf_repo_url || '',
      repo_url: hw.repo_url || 'https://github.com/saddestmartian/phylotic',
      cold_pp_tps: Number(tCold.prompt_per_second || 0),
      cold_prompt_n: Number(tCold.prompt_n || ppTargetTok),
      cold_ttft_ms: Number(tCold.prompt_ms || 0),
      warm_ttft_ms: Number(tWarm.prompt_ms || 0),
      warm_cache_n: Number(tWarm.cache_n || 0),
      decode_t0_tps: Number(tT0.predicted_per_second || 0),
      decode_t0_msr: Number(tT0.ms_per_round || 0),
      decode_t0_emit: Number(tT0.spec_emit_per_round || 0),
      decode_t1_tps: Number(tT1.predicted_per_second || 0),
      decode_t1_msr: Number(tT1.ms_per_round || 0),
      sam_tps: tSam ? Number(tSam.predicted_per_second || 0) : 0,
      sam_rounds: tSam ? Number(tSam.sam_rounds || 0) : 0,
      has_sam: !!tSam,
      wall_s: wallS,
      timestamp: new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC'
    };

    fill.style.width = '100%';
    pct.textContent = `DONE · ${wallS.toFixed(1)}s`;
    lbl.textContent = `Fast Benchmark complete (${wallS.toFixed(1)}s) — Share Perf unlocked!`;
    box.textContent += `\nDone in ${wallS.toFixed(1)}s! Click "Share Perf" in the header to export your branded 1200x630 PNG card.`;
    box.scrollTop = box.scrollHeight;
  } catch (e) {
    fill.classList.add('err');
    fill.style.width = '100%';
    lbl.textContent = `Benchmark error: ${e.message || e}`;
    box.textContent += `\nBenchmark error: ${e.message || e}`;
  } finally {
    benchRunning = false;
    $('runState').textContent = 'Ready';
    updateActionLockState();
    pollTelemetry();
  }
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function buildShareSummaryText(b) {
  const parts = [
    `Phylotic Benchmark — ${b.model_id}${b.quant_recipe ? ' (' + b.quant_recipe + ')' : ''}`,
    `Hardware: ${b.gpu_name}${b.vram_gib > 0 ? ' (' + b.vram_gib.toFixed(1) + ' GiB VRAM)' : ''}` +
      `${b.cpu_name ? ' | ' + b.cpu_name : ''}` +
      `${b.ram_gib > 0 ? ' | ' + Math.round(b.ram_gib) + ' GiB RAM' : ''}` +
      `${b.cuda_version ? ' | CUDA ' + b.cuda_version : ''}`,
    `Perf: Decode ${fmtNum(b.decode_t0_tps, 1)} t/s (T=0) / ${fmtNum(b.decode_t1_tps, 1)} t/s (T=1.0)` +
      ` | Prefill ${fmtNum(b.cold_pp_tps, 0)} pp/s | Warm TTFT ${fmtNum(b.warm_ttft_ms, 1)} ms` +
      (b.has_sam && b.sam_tps > 0 ? ` | SAM Code-Edit ${fmtNum(b.sam_tps, 1)} t/s` : ''),
    `Engine: ${b.repo_url || 'https://github.com/saddestmartian/phylotic'}`
  ];
  if (b.hf_repo_url) parts.push(`Weights: ${b.hf_repo_url}`);
  return parts.join('\n');
}

function renderShareCardCanvas(b) {
  const canvas = $('shareCanvas');
  const ctx = canvas.getContext('2d');
  const W = 1200, H = 630;

  // Base dark navy background (#080d1a)
  ctx.fillStyle = '#080d1a';
  ctx.fillRect(0, 0, W, H);

  // Cyan & emerald ambient radial glows
  const g1 = ctx.createRadialGradient(180, 90, 20, 180, 90, 560);
  g1.addColorStop(0, 'rgba(56, 189, 248, 0.24)');
  g1.addColorStop(1, 'rgba(8, 13, 26, 0)');
  ctx.fillStyle = g1;
  ctx.fillRect(0, 0, W, H);

  const g2 = ctx.createRadialGradient(1040, 540, 20, 1040, 540, 540);
  g2.addColorStop(0, 'rgba(52, 211, 153, 0.22)');
  g2.addColorStop(1, 'rgba(8, 13, 26, 0)');
  ctx.fillStyle = g2;
  ctx.fillRect(0, 0, W, H);

  // Subtle precision grid
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.05)';
  ctx.lineWidth = 1;
  for (let gx = 40; gx < W; gx += 40) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
  for (let gy = 40; gy < H; gy += 40) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

  // Top cyan-to-emerald accent stripe
  const topGrad = ctx.createLinearGradient(0, 0, W, 0);
  topGrad.addColorStop(0, '#38bdf8');
  topGrad.addColorStop(0.55, '#34d399');
  topGrad.addColorStop(1, '#a78bfa');
  ctx.fillStyle = topGrad;
  ctx.fillRect(0, 0, W, 6);

  // Brand header
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 34px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
  ctx.fillText('PHYLOTIC', 48, 66);

  ctx.fillStyle = '#38bdf8';
  ctx.font = '600 15px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
  ctx.fillText('BLACKWELL sm_120a · EXACT SPEC TVD=0 · VERIFIED FAST BENCHMARK', 240, 62);

  // Top-right verified pill
  drawRoundedRect(ctx, W - 266, 36, 218, 34, 17);
  ctx.fillStyle = 'rgba(52, 211, 153, 0.14)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.55)';
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.fillStyle = '#34d399';
  ctx.font = '700 13px ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(`VERIFIED IN ${b.wall_s.toFixed(1)}s`, W - 242, 58);

  // Model hero panel
  drawRoundedRect(ctx, 48, 94, W - 96, 108, 16);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#8a9bb8';
  ctx.font = '700 12px ui-sans-serif, system-ui, sans-serif';
  ctx.fillText('ACTIVE MODEL & QUANTIZATION RECIPE', 72, 122);

  ctx.fillStyle = '#f8fafc';
  ctx.font = '800 32px ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(b.model_id, 72, 162);

  const subMeta = [
    b.quant_recipe || b.model_family,
    b.drafter_mode ? `Drafter: ${b.drafter_mode}` : '',
    b.kv_mode ? `KV: ${b.kv_mode}` : '',
    b.max_ctx > 0 ? `Max Ctx: ${fmtK(b.max_ctx)}` : ''
  ].filter(Boolean).join('  ·  ');
  ctx.fillStyle = '#93c5fd';
  ctx.font = '600 15px ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(subMeta, 72, 188);

  // 4 KPI Metric Cards
  const kpis = [
    {
      label: 'SPEC DECODE (T=0 / T=1)',
      val: `${fmtNum(b.decode_t0_tps, 1)} t/s`,
      sub: `T=1.0: ${fmtNum(b.decode_t1_tps, 1)} t/s · ${b.decode_t0_msr > 0 ? fmtNum(b.decode_t0_msr, 2) + ' ms/r' : '—'}`,
      color: '#38bdf8'
    },
    {
      label: `COLD PREFILL (${fmtK(b.cold_prompt_n)})`,
      val: `${fmtNum(b.cold_pp_tps, 0)} pp/s`,
      sub: `Cold TTFT: ${fmtNum(b.cold_ttft_ms, 1)} ms`,
      color: '#34d399'
    },
    {
      label: 'WARM PREFIX TTFT',
      val: `${fmtNum(b.warm_ttft_ms, 1)} ms`,
      sub: b.warm_cache_n > 0 ? `KV Cache Hit: ${fmtK(b.warm_cache_n)} tok` : 'Prefix Cache Reuse',
      color: '#fbbf24'
    },
    b.has_sam && b.sam_tps > 0
      ? {
          label: 'CODE-EDIT SAM K=63',
          val: `${fmtNum(b.sam_tps, 1)} t/s`,
          sub: b.sam_rounds > 0 ? `SAM rounds: ${b.sam_rounds} (TVD=0)` : 'Code-Edit Speculation',
          color: '#a78bfa'
        }
      : {
          label: 'ROUND TIME / EMIT',
          val: b.decode_t0_msr > 0 ? `${fmtNum(b.decode_t0_msr, 2)} ms/r` : '—',
          sub: b.decode_t0_emit > 0 ? `${fmtNum(b.decode_t0_emit, 2)} tok/round` : 'Exact Speculative',
          color: '#a78bfa'
        }
  ];

  const cardW = 262, cardH = 166, gap = 18.6, startX = 48, startY = 228;
  kpis.forEach((k, i) => {
    const cx = startX + i * (cardW + gap);
    drawRoundedRect(ctx, cx, startY, cardW, cardH, 16);
    ctx.fillStyle = 'rgba(14, 21, 37, 0.92)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(30, 42, 66, 0.95)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Accent bar inside top of tile
    drawRoundedRect(ctx, cx + 18, startY + 18, 38, 4, 2);
    ctx.fillStyle = k.color;
    ctx.fill();

    ctx.fillStyle = '#8a9bb8';
    ctx.font = '700 11.5px ui-sans-serif, system-ui, sans-serif';
    ctx.fillText(k.label, cx + 18, startY + 46);

    ctx.fillStyle = k.color;
    ctx.font = '800 34px ui-sans-serif, system-ui, sans-serif';
    ctx.fillText(k.val, cx + 18, startY + 102);

    ctx.fillStyle = '#cbd5e1';
    ctx.font = '500 13px ui-sans-serif, system-ui, sans-serif';
    ctx.fillText(k.sub, cx + 18, startY + 142);
  });

  // Host Hardware Spec Strip
  drawRoundedRect(ctx, 48, 424, W - 96, 118, 16);
  ctx.fillStyle = 'rgba(12, 18, 32, 0.9)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.25)';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  ctx.fillStyle = '#8a9bb8';
  ctx.font = '700 12px ui-sans-serif, system-ui, sans-serif';
  ctx.fillText('HOST HARDWARE SPECIFICATIONS', 72, 452);

  const gpuSpec = `${b.gpu_name}${b.vram_gib > 0 ? ' · ' + b.vram_gib.toFixed(1) + ' GiB VRAM' : ''}`;
  const ramSpec = b.ram_gib > 0 ? `${Math.round(b.ram_gib)} GiB System RAM` : 'System RAM';
  const cudaSpec = b.cuda_version ? `CUDA ${b.cuda_version}${b.driver_version ? ' (Driver ' + b.driver_version + ')' : ''}` : 'CUDA sm_120a';
  const cpuSpec = b.cpu_name || 'Host CPU';

  ctx.fillStyle = '#e6eefc';
  ctx.font = '700 18px ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(`GPU:  ${gpuSpec}`, 72, 486);
  ctx.fillText(`CUDA: ${cudaSpec}`, 680, 486);
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '600 16px ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(`CPU:  ${cpuSpec.slice(0, 52)}`, 72, 520);
  ctx.fillText(`RAM:  ${ramSpec}`, 680, 520);

  // Footer
  ctx.fillStyle = '#38bdf8';
  ctx.font = '700 15px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.fillText(b.repo_url || 'https://github.com/saddestmartian/phylotic', 48, 592);

  if (b.hf_repo_url) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '500 13.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    ctx.fillText(b.hf_repo_url.replace('https://', ''), 48, 613);
  }

  ctx.fillStyle = '#64748b';
  ctx.font = '600 13px ui-sans-serif, system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText(b.timestamp, W - 48, 594);
  ctx.textAlign = 'left';
}

function openShareModal() {
  if (!verifiedBench || verifiedBench.model_id !== currentModelId) return;
  renderShareCardCanvas(verifiedBench);
  $('shareTextPreview').value = buildShareSummaryText(verifiedBench);
  $('btnCopyShare').textContent = 'Copy Share Text';
  $('shareModal').classList.add('open');
}

function closeShareModal() {
  $('shareModal').classList.remove('open');
}

function downloadSharePng() {
  if (!verifiedBench) return;
  const canvas = $('shareCanvas');
  const link = document.createElement('a');
  const slug = (verifiedBench.model_family || 'phylotic').replace(/[^a-z0-9_-]/gi, '-').toLowerCase();
  link.download = `phylotic-perf-${slug}.png`;
  link.href = canvas.toDataURL('image/png');
  link.click();
}

async function copyShareText() {
  const txt = $('shareTextPreview').value;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(txt);
    } else {
      $('shareTextPreview').select();
      document.execCommand('copy');
    }
    $('btnCopyShare').textContent = 'Copied!';
    setTimeout(() => { $('btnCopyShare').textContent = 'Copy Share Text'; }, 1800);
  } catch (_) {
    $('shareTextPreview').select();
    document.execCommand('copy');
    $('btnCopyShare').textContent = 'Copied!';
  }
}

async function runPrompt(temp = 0.0) {
  if (busy || switchingModel || benchRunning) return;
  busy = true;
  updateActionLockState();
  $('runState').textContent = `Running (T=${temp})...`;
  const box = $('outBox');
  box.textContent = '';
  try {
    const maxTok = activePreset === 'sam' ? 768 : 384;
    const resp = await fetch(apiUrl('/v1/chat/completions'), {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model: currentModelId || 'Qwen4-35B-A3B-MDD',
        messages: [{role: 'user', content: $('promptBox').value}],
        temperature: temp, top_p: 0.95, top_k: 20, max_tokens: maxTok, stream: true
      })
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      box.textContent = `HTTP ${resp.status}: ${errTxt}`;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data: ')) continue;
        const payload = ln.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const j = JSON.parse(payload);
          const delta = j.choices?.[0]?.delta;
          if (delta?.reasoning_content) box.textContent += delta.reasoning_content;
          if (delta?.content) box.textContent += delta.content;
          box.scrollTop = box.scrollHeight;
        } catch (_) {}
      }
    }
  } catch (e) {
    box.textContent = 'Error: ' + e;
  } finally {
    busy = false;
    updateActionLockState();
    $('runState').textContent = 'Ready';
    pollTelemetry();
  }
}

async function runWarmTest() {
  if (busy || switchingModel || benchRunning) return;
  $('runState').textContent = 'Pass 1/2 (Cold Prefill)...';
  await runPrompt(0.0);
  $('runState').textContent = 'Pass 2/2 (Warm Prefix Hit)...';
  await runPrompt(0.0);
}

async function runBatchBurst(c = 4) {
  if (busy || switchingModel || benchRunning) return;
  busy = true;
  updateActionLockState();
  $('runState').textContent = `Running Batch Burst (c=${c})...`;
  const box = $('outBox');
  box.textContent = `=== Continuous Batching Burst (c=${c}, unique prompts, max_tokens=256, T=0.0) ===\n`;
  const burstPrompts = [
    'Write a clean C++20 thread-safe LRU cache with O(1) get/put and explain locking.',
    'Derive the closed-form solution for a_n = 4*a_{n-1} - 3*a_{n-2} + 2^n with a_0=1, a_1=3.',
    'Implement a Python persistent red-black tree insert with concise invariant proofs.',
    'Explain Blackwell sm_120a TMA async tensor loads and shared-memory swizzling.'
  ];
  const t0 = performance.now();
  try {
    const res = await Promise.all(Array.from({length: c}, (_, i) =>
      postChatJson(`[Slot ${i}] ${burstPrompts[i % burstPrompts.length]}`, {max_tokens: 256, temperature: 0.0, seed: 300 + i, enable_thinking: false})
    ));
    const wallS = Math.max(0.001, (performance.now() - t0) / 1000);
    let totTok = 0, maxTtft = 0;
    res.forEach((d, i) => {
      const t = d.timings || {};
      const n = Number(d.usage?.completion_tokens || t.predicted_n || 0);
      totTok += n;
      maxTtft = Math.max(maxTtft, Number(t.prompt_ms || 0));
      box.textContent += `  [Slot ${i}] ${n} tok · ${fmtNum(t.predicted_per_second, 1)} t/s · TTFT ${fmtNum(t.prompt_ms, 1)} ms\n`;
    });
    const agg = totTok / wallS;
    box.textContent += `\nAggregate E2E: ${fmtNum(agg, 1)} tok/s (${totTok} tok in ${wallS.toFixed(2)}s · ${fmtNum(agg / c, 1)} t/s/req · max TTFT ${fmtNum(maxTtft, 1)} ms)`;
    box.scrollTop = box.scrollHeight;
  } catch (e) {
    box.textContent += `Batch Burst error: ${e.message || e}`;
  } finally {
    busy = false;
    updateActionLockState();
    $('runState').textContent = 'Ready';
    pollTelemetry();
  }
}

$('sparkWrap').addEventListener('mousemove', e => {
  const rect = $('sparkWrap').getBoundingClientRect();
  if (rect.width <= 0) return;
  lastMouseX = Math.max(0, Math.min(600, ((e.clientX - rect.left) / rect.width) * 600));
  renderSparkHover(lastMouseX);
});
$('sparkWrap').addEventListener('mouseleave', () => {
  lastMouseX = null;
  renderSparkHover(null);
});
$('promptBox').addEventListener('input', updatePromptMeta);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeShareModal(); });

updatePromptMeta();
updateActionLockState();
loadModelCatalog();
pollTelemetry();
setInterval(pollTelemetry, 350);
</script>
</body>
</html>
)PHYLOTIC_P3";

static constexpr const char* kPhyloticDashboardHtmlParts[] = {
    kPhyloticDashboardHtmlPart0,
    kPhyloticDashboardHtmlPart1,
    kPhyloticDashboardHtmlPart2,
    kPhyloticDashboardHtmlPart3
};
static constexpr std::size_t kPhyloticDashboardHtmlPartsCount =
    sizeof(kPhyloticDashboardHtmlParts) / sizeof(kPhyloticDashboardHtmlParts[0]);

} // namespace optc
