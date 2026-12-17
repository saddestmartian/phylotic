#pragma once
// Embedded Zero-Dependency Real-Time Telemetry Cockpit for Phylotic (`GET /`)
// Served directly by the single phylotic binary at http://127.0.0.1:<port>/

namespace optc {

static constexpr const char* kPhyloticDashboardHtml = R"PHYLOTIC_HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Phylotic — Live Blackwell Telemetry Cockpit</title>
<style>
  :root {
    --bg: #070a10;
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
    padding: 20px 24px 40px;
  }
  .wrap { max-width: 1360px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 14px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .dot {
    width: 12px; height: 12px; border-radius: 50%; background: var(--green);
    box-shadow: 0 0 12px var(--green);
  }
  .dot.busy { background: var(--accent); box-shadow: 0 0 16px var(--accent); animation: pulse 0.8s infinite alternate; }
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
    padding: 5px 12px; font-size: 12px; color: var(--muted);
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

  /* Speculative Mix Ribbon */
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

  /* Interactive Sparkline Wrapper */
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
  .claim .c-ref { font-size: 16px; font-weight: 700; color: var(--green); margin-top: 3px; }
  .claim .c-live { font-size: 11px; color: var(--accent); margin-top: 2px; font-variant-numeric: tabular-nums; }

  /* Preset Pill Bar */
  .preset-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 8px;
  }
  .preset-lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; margin-right: 2px; }
  .preset-pill {
    background: rgba(23, 35, 58, 0.8); color: var(--muted); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 10px; font-size: 11px; font-weight: 600;
    cursor: pointer; transition: all .15s ease;
  }
  .preset-pill:hover { color: var(--text); border-color: var(--accent); background: #1a2944; }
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
    border-radius: 8px; padding: 8px 13px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: all .15s ease;
  }
  button:hover { background: #1f3152; border-color: var(--accent); }
  button.primary { background: linear-gradient(90deg, #0284c7, #6366f1); border-color: transparent; }
  button.primary:hover { filter: brightness(1.12); }
  button:disabled { opacity: .45; cursor: not-allowed; }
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
</style>
</head>
<body>
<div class="wrap">
  <header>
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
      <div class="spec-ribbon" title="Speculative round breakdown (5L DMTP vs SAM K=63 vs T1 tail)">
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
        <span>Verified RTX 5090 Claims vs Live Session</span>
        <span class="tag">EXACT SPEC TVD=0</span>
      </div>
      <div class="claims">
        <div class="claim">
          <div class="c-name">Uncached DMTP Decode (1K)</div>
          <div class="c-ref">1,053 mean · 1,439 peak</div>
          <div id="clDecode" class="c-live">Live peak: —</div>
        </div>
        <div class="claim">
          <div class="c-name">Cold Prefill (64K / 1M)</div>
          <div class="c-ref">61.2K / 47.2K pp/s</div>
          <div id="clPrefill" class="c-live">Live peak: —</div>
        </div>
        <div class="claim">
          <div class="c-name">Round Time (1K / 64K / 512K)</div>
          <div class="c-ref">4.64 / 4.87 / 5.39 ms/r</div>
          <div id="clMsr" class="c-live">Last round: —</div>
        </div>
        <div class="claim">
          <div class="c-name">Warm Prefix TTFT (1K→1M)</div>
          <div class="c-ref">5.2 – 7.8 ms</div>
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
        <button type="button" class="preset-pill" data-preset="sam" onclick="applyPreset('sam')">Code Refactor (SAM)</button>
        <button type="button" class="preset-pill" data-preset="needle" onclick="applyPreset('needle')">Needle Haystack</button>
        <span id="promptMeta" class="preset-meta"></span>
      </div>
      <div class="preset-bar" style="margin-top:-2px;">
        <span class="preset-lbl">Target Ctx:</span>
        <button type="button" class="preset-pill ctx-pill active" data-ctx="1" onclick="applyTargetCtx(1)">1K</button>
        <button type="button" class="preset-pill ctx-pill" data-ctx="8" onclick="applyTargetCtx(8)">8K</button>
        <button type="button" class="preset-pill ctx-pill" data-ctx="32" onclick="applyTargetCtx(32)">32K</button>
        <button type="button" class="preset-pill ctx-pill" data-ctx="64" onclick="applyTargetCtx(64)">64K</button>
      </div>
      <textarea id="promptBox" oninput="updatePromptMeta()">Derive the closed-form solution for the recurrence a_n = 5*a_{n-1} - 6*a_{n-2} + 2^n with a_0 = 1, a_1 = 4, and verify a_4.</textarea>
      <div class="console-controls">
        <button id="btnSend" class="primary" onclick="runPrompt(0.0)">Stream (T=0)</button>
        <button id="btnSendDef" onclick="runPrompt(0.7)">Stream (T=0.7)</button>
        <button id="btnSendStoch" onclick="runPrompt(1.0)">Stream (T=1.0)</button>
        <button id="btnWarm" onclick="runWarmTest()">Verify Warm TTFT (2x)</button>
        <button onclick="document.getElementById('outBox').textContent=''">Clear</button>
      </div>
      <div id="outBox" class="out-box">Click "Stream Prompt" or send any OpenAI / Anthropic API request to watch live telemetry update in real time.</div>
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

<script>
const $ = id => document.getElementById(id);
let busy = false;
let currentModelId = 'Qwen4-35B-A3B-MDD';
let activePreset = 'math';
let activeTargetCtxK = 1;
let sparkPts = [];
let lastMouseX = null;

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

function buildSyntheticCodeContext(targetToks, embedNeedle = false) {
  // ~340 tokens per synthetic CUDA module (~1070 chars); calibrated to hit 1K / 8K / 32K / 64K cleanly
  const totalMods = Math.max(1, Math.round(targetToks / 340));
  const needleMod = Math.floor(totalMods * 0.62);
  const ops = ['rmsnorm_q8', 'rope_interleaved', 'gdn_state_scan', 'qsa_flash_tile', 'moe_nvfp4_gemv', 'kv_quant_pack'];
  const chunks = [];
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
  if (name === 'needle' && activeTargetCtxK < 8) activeTargetCtxK = 64;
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
  } else {
    dotDec.style.display = 'none';
  }

  if (best.yPp != null) {
    dotPp.style.left = `${xPct.toFixed(2)}%`;
    dotPp.style.top = `${((best.yPp / h) * 100).toFixed(2)}%`;
    dotPp.style.display = 'block';
  } else {
    dotPp.style.display = 'none';
  }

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
    renderSparkHover(null);
    return;
  }

  const decVals = rows.map(r => r.predicted_per_second || 0);
  const ppVals  = rows.map(r => r.prompt_per_second || 0);
  const liveTps = hasLive ? Number(d.live_tps || 0) : 0;
  const maxDec = Math.max(400, ...decVals, liveTps) * 1.12;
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

  const decPts = [];
  const ppPts = [];
  const pts = [];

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
      live_tps: liveTps,
      live_tokens: d.live_tokens || 0,
      prompt_n: d.live_prompt_n || 0,
      cache_n: d.live_cache_n || 0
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
  if (hasLive) {
    $('sparkMeta').textContent = `LIVE ${fmtNum(liveTps, 1)} t/s · ${rows.length} reqs · Peak ${fmtNum(peakDec, 1)}`;
  } else {
    $('sparkMeta').textContent = `Last ${rows.length} reqs · Dec ${fmtNum(avgDec, 1)} avg / ${fmtNum(peakDec, 1)} peak`;
  }
  $('sparkAxis').textContent = posPp.length ? `Peak Cold PP: ${fmtNum(Math.max(...posPp), 0)} pp/s` : 'Peak Cold PP: —';
}

function updateSpecRibbon(lt) {
  const dmtpR = Math.max(0, Number(lt?.dmtp_rounds || 0));
  const samR  = Math.max(0, Number(lt?.sam_rounds || 0));
  const t1R   = Math.max(0, Number(lt?.t1_tail_rounds || 0));
  const total = dmtpR + samR + t1R;

  if (total > 0) {
    const pDmtp = (dmtpR / total) * 100;
    const pSam  = (samR / total) * 100;
    const pT1   = (t1R / total) * 100;
    $('segDmtp').style.width = `${dmtpR > 0 ? Math.max(4, pDmtp).toFixed(1) : 0}%`;
    $('segSam').style.width  = `${samR > 0 ? Math.max(6, pSam).toFixed(1) : 0}%`;
    $('segT1').style.width   = `${t1R > 0 ? Math.max(4, pT1).toFixed(1) : 0}%`;
    $('chipDmtp').textContent = `5L DMTP ${Math.round(pDmtp)}% (${dmtpR})`;
    $('chipSam').textContent  = samR > 0 ? `SAM K=63 ${Math.round(pSam)}% (${samR})` : 'SAM K=63 0';
  } else {
    $('segDmtp').style.width = '0%';
    $('segSam').style.width  = '0%';
    $('segT1').style.width   = '0%';
    $('chipDmtp').textContent = '5L DMTP 0';
    $('chipSam').textContent  = 'SAM K=63 0';
  }

  const chipSam = $('chipSam');
  chipSam.classList.toggle('sam-hot', samR > 0);
  chipSam.classList.toggle('sam-idle', samR <= 0);

  const chipT1 = $('chipT1');
  if (t1R > 0) {
    chipT1.style.display = 'inline-block';
    chipT1.textContent = `T1 ${t1R}`;
  } else {
    chipT1.style.display = 'none';
  }
}

async function pollTelemetry() {
  try {
    const r = await fetch('/v1/telemetry');
    if (!r.ok) return;
    const d = await r.json();
    const modelName = d.model_id || 'Qwen4-35B-A3B-MDD';
    currentModelId = modelName;

    $('pGpu').textContent = d.gpu_name || 'RTX 5090 sm_120a';
    $('pModel').textContent = modelName;
    $('pDrafter').textContent = d.drafter_mode || (d.drafter_b ? `DMTP B=${d.drafter_b}` : 'Plain T=1');
    $('pKv').textContent = d.kv_mode || 'K8V8';
    $('pLoop').textContent = 'L' + (d.loop_depth ?? 1);
    $('pMaxCtx').textContent = d.max_ctx ? Number(d.max_ctx).toLocaleString() : '—';

    const dot = $('statusDot');
    if (d.active_generation) dot.classList.add('busy'); else dot.classList.remove('busy');

    const lt = d.last_timings || {};
    const hist = d.history || [];

    // Decode KPI: Median as primary idle display (or live streaming tok/s while active), Last in subtitle (Peak lives in Claims card)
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

    // Prefill KPI: Median Prefill (pp/s) as primary display + Last turn pp/s (even when cached!) + Warm TTFT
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

    const kPpEl = $('kPp');
    kPpEl.classList.remove('compact');
    kPpEl.textContent = fmtNum(medPp > 0 ? medPp : lastPp, 0);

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

    // Round Time & Speculative Mix Ribbon
    const sr = lt.spec_rounds || ((lt.dmtp_rounds || 0) + (lt.sam_rounds || 0) + (lt.t1_tail_rounds || 0));
    const msr = (lt.ms_per_round || 0) > 0 ? lt.ms_per_round : (sr > 0 ? ((lt.decode_ms || 0) / sr) : 0);
    const emit = lt.spec_emit_per_round || 0;
    $('kMsr').textContent = msr > 0 ? `${fmtNum(msr, 2)} ms` : '—';
    $('kMsrSub').textContent = `emit/r: ${emit > 0 ? fmtNum(emit, 2) : '—'} · rounds: ${sr}`;
    updateSpecRibbon(lt);

    // VRAM & Live Active Context Gauge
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

    // Claims comparison card
    $('clDecode').textContent = `Live peak: ${fmtNum(d.peak_decode_tps, 1)} t/s`;
    $('clPrefill').textContent = `Live peak: ${fmtNum(d.peak_prefill_tps, 0)} pp/s`;
    $('clMsr').textContent = msr > 0 ? `Last: ${fmtNum(msr, 2)} ms/r (${fmtNum(emit, 2)} emit/r)` : 'Last: —';
    $('clTtft').textContent = `Best warm: ${bestWarm}${bestCachePct > 0 ? ` · Cache ${Math.round(bestCachePct)}%` : ''}`;

    // Sparkline & History Table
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
        const cacheCell = cN > 0
          ? `${cN.toLocaleString()} <span class="muted-pct">(${cPct}%)</span>`
          : '0';
        const samBadge = (h.sam_rounds || 0) > 0
          ? `<span class="sam-mini" title="SAM K=63: ${h.sam_rounds}r · DMTP: ${h.dmtp_rounds || 0}r">SAM</span>`
          : '';
        return `
        <tr>
          <td>#${h.id}</td>
          <td>${pN.toLocaleString()}</td>
          <td>${cacheCell}</td>
          <td>${ppCell}</td>
          <td style="color:var(--accent);font-weight:700;">${fmtNum(h.predicted_per_second, 1)}</td>
          <td>${(h.ms_per_round || 0) > 0 ? fmtNum(h.ms_per_round, 2) : '—'}</td>
          <td>${(h.spec_emit_per_round || 0) > 0 ? fmtNum(h.spec_emit_per_round, 2) : '—'}${samBadge}</td>
        </tr>`;
      }).join('');
    }
  } catch (_) {}
}

async function runPrompt(temp = 0.0) {
  if (busy) return;
  busy = true;
  $('btnSend').disabled = $('btnSendDef').disabled = $('btnSendStoch').disabled = $('btnWarm').disabled = true;
  $('runState').textContent = `Running (T=${temp})...`;
  const box = $('outBox');
  box.textContent = '';
  try {
    const maxTok = activePreset === 'sam' ? 768 : 384;
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model: currentModelId || 'Qwen4-35B-A3B-MDD',
        messages: [{role: 'user', content: $('promptBox').value}],
        temperature: temp, top_p: 0.95, top_k: 20, max_tokens: maxTok, stream: true
      })
    });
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
    $('btnSend').disabled = $('btnSendDef').disabled = $('btnSendStoch').disabled = $('btnWarm').disabled = false;
    $('runState').textContent = 'Ready';
    pollTelemetry();
  }
}

async function runWarmTest() {
  if (busy) return;
  $('runState').textContent = 'Pass 1/2 (Cold Prefill)...';
  await runPrompt(0.0);
  $('runState').textContent = 'Pass 2/2 (Warm Prefix Hit)...';
  await runPrompt(0.0);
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

updatePromptMeta();
pollTelemetry();
setInterval(pollTelemetry, 350);
</script>
</body>
</html>
)PHYLOTIC_HTML";

} // namespace optc
