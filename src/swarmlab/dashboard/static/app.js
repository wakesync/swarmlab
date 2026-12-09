// SwarmLab cluster console. Safe DOM only: every data value goes through textContent.
"use strict";

(function () {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const STATE_URL = "/api/state";
  const EVENTS_URL = "/api/events";
  const HEALTH_URL = "/healthz";
  const BACKOFF_MIN_MS = 1000;
  const BACKOFF_MAX_MS = 30000;
  const POLL_MS = 3000;
  // Server liveness pings arrive every 15s on an idle stream; allow two misses plus slack.
  const STALE_MS = 45000;
  const MAX_HISTORY = 240;
  const MAX_ADVANCES = 12;
  const PHASES = ["thinking", "patching", "compiling", "witness-vm", "recorded"];
  const STATUSES = ["online", "degraded", "offline"];

  const ui = {
    nodeFilter: "",
    phaseFilter: "",
    problem: "",
    mode: "proxy",
    conn: "wait",
    lastFrameAt: 0,
  };

  // problem_id -> [{t, metric, attempt, contributor, delta}]
  const history = new Map();
  let latest = null;

  function $(id) {
    return document.getElementById(id);
  }

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svg(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const key of Object.keys(attrs)) node.setAttribute(key, String(attrs[key]));
    if (text !== undefined) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function num(value, fallback) {
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  }

  function str(value) {
    return typeof value === "string" ? value : "";
  }

  function arr(value) {
    return Array.isArray(value) ? value : [];
  }

  const intFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

  function fmtInt(value) {
    return intFmt.format(num(value, 0));
  }

  function fmtFixed(value, digits) {
    const n = num(value, NaN);
    return Number.isFinite(n) ? n.toFixed(digits) : "-";
  }

  function fmtMetric(value) {
    const n = num(value, NaN);
    return Number.isFinite(n) ? String(n) : "-";
  }

  // Signed metric change: "+" when the metric rose, "-" when it fell, no sign for zero.
  function fmtSigned(value, digits) {
    const n = num(value, NaN);
    if (!Number.isFinite(n)) return "-";
    const text = Math.abs(n).toFixed(digits);
    if (Number(text) === 0) return text;
    return (n > 0 ? "+" : "-") + text;
  }

  // Direction-aware signed change for a frontier point. Prefers the observed metric
  // movement; otherwise derives the sign from an explicit direction; otherwise "-".
  function signedChange(change, magnitude, direction) {
    if (Number.isFinite(change)) return change;
    const d = num(magnitude, NaN);
    if (!Number.isFinite(d)) return NaN;
    const dir = str(direction).toLowerCase();
    if (dir === "minimize") return -d;
    if (dir === "maximize") return d;
    return NaN;
  }

  function fmtCompact(value) {
    const n = num(value, 0);
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e4) return (n / 1e3).toFixed(1) + "k";
    return fmtInt(n);
  }

  function fmtDuration(seconds) {
    const s = Math.max(0, Math.floor(num(seconds, 0)));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    if (m >= 60) return Math.floor(m / 60) + "h" + String(m % 60).padStart(2, "0") + "m";
    return m + ":" + String(rem).padStart(2, "0");
  }

  function parseTime(value) {
    const t = Date.parse(str(value));
    return Number.isFinite(t) ? t : NaN;
  }

  function fmtClock(value) {
    const t = typeof value === "number" ? value : parseTime(value);
    if (!Number.isFinite(t)) return "-";
    const d = new Date(t);
    return [d.getHours(), d.getMinutes(), d.getSeconds()]
      .map((part) => String(part).padStart(2, "0"))
      .join(":");
  }

  function shortId(value, length) {
    const s = str(value);
    return s.length > length ? s.slice(0, length) : s || "-";
  }

  // Connection badge
  function setConn(state, detail) {
    ui.conn = state;
    const badge = $("conn-badge");
    let label = "CONNECTING";
    let cls = "badge-wait";
    if (state === "live") {
      label = ui.mode === "demo" ? "DEMO" : "LIVE";
      cls = ui.mode === "demo" ? "badge-demo" : "badge-live";
    } else if (state === "polling") {
      label = ui.mode === "demo" ? "DEMO" : "LIVE";
      cls = ui.mode === "demo" ? "badge-demo" : "badge-live";
    } else if (state === "reconnecting") {
      label = "RECONNECTING";
      cls = "badge-wait";
    } else if (state === "down") {
      label = "RECONNECTING";
      cls = "badge-down";
    }
    badge.className = "badge " + cls;
    badge.textContent = label;
    $("conn-detail").textContent = detail || "";
  }

  // Frontier history tracking
  function recordFrontier(frontier) {
    for (const entry of frontier) {
      const pid = str(entry.problem_id);
      const metric = num(entry.best_metric, NaN);
      if (!pid || !Number.isFinite(metric)) continue;
      let series = history.get(pid);
      if (!series) {
        series = [];
        history.set(pid, series);
      }
      const attempt = str(entry.best_attempt_id);
      const last = series[series.length - 1];
      if (last && last.attempt === attempt && last.metric === metric) continue;
      const t = parseTime(entry.updated_at);
      series.push({
        t: Number.isFinite(t) ? t : Date.now(),
        metric: metric,
        attempt: attempt,
        contributor: str(entry.contributor_id),
        delta: num(entry.marginal_delta, 0),
        change: last ? metric - last.metric : NaN,
        direction: str(entry.direction),
      });
      if (series.length > MAX_HISTORY) series.splice(0, series.length - MAX_HISTORY);
    }
  }

  function syncOptions(select, values, allLabel) {
    const current = select.value;
    const existing = Array.from(select.options).map((o) => o.value);
    const wanted = [""].concat(values);
    if (existing.length === wanted.length && existing.every((v, i) => v === wanted[i])) return;
    clear(select);
    const all = el("option", null, allLabel);
    all.value = "";
    select.appendChild(all);
    for (const value of values) {
      const opt = el("option", null, value);
      opt.value = value;
      select.appendChild(opt);
    }
    select.value = wanted.includes(current) ? current : "";
  }

  // Top bar
  function renderTopbar(snap) {
    $("cluster-name").textContent = str(snap.cluster_name) || "cluster";
    $("kpi-nodes").textContent = fmtInt(snap.online_nodes) + " / " + fmtInt(snap.node_count);
    $("kpi-vms").textContent = fmtInt(snap.total_active_microvms);
    let used = 0;
    let max = 0;
    for (const node of arr(snap.nodes)) {
      const lock = node && typeof node.build_lock === "object" && node.build_lock ? node.build_lock : {};
      used += num(lock.used, 0);
      max += num(lock.max, 0);
    }
    $("kpi-locks").textContent = fmtInt(used) + " / " + fmtInt(max);
    let tps = 0;
    for (const backend of arr(snap.inference_backends)) tps += num(backend.tokens_per_second, 0);
    $("kpi-tps").textContent = fmtCompact(tps);
    $("kpi-rollouts").textContent = fmtInt(arr(snap.active_rollouts).length);
    $("generated-at").textContent = "snapshot " + fmtClock(snap.generated_at);

    const problems = new Set();
    for (const f of arr(snap.frontier)) if (str(f.problem_id)) problems.add(str(f.problem_id));
    for (const r of arr(snap.active_rollouts)) if (str(r.problem_id)) problems.add(str(r.problem_id));
    const sorted = Array.from(problems).sort();
    syncOptions($("problem-select"), sorted, "All problems");
    ui.problem = $("problem-select").value;
  }

  // Node grid
  function meter(label, pct, valueText) {
    const row = el("div", "metric");
    row.appendChild(el("span", "metric-label", label));
    const bar = el("div", "bar");
    const fill = el("div", "bar-fill");
    const clamped = Math.max(0, Math.min(100, num(pct, 0)));
    fill.style.width = clamped.toFixed(1) + "%";
    if (clamped >= 90) fill.classList.add("crit");
    else if (clamped >= 75) fill.classList.add("hot");
    bar.appendChild(fill);
    row.appendChild(bar);
    row.appendChild(el("span", "metric-val", valueText));
    return row;
  }

  function renderNodes(snap) {
    const grid = $("node-grid");
    clear(grid);
    const nodes = arr(snap.nodes);
    const ids = [];
    for (const node of nodes) {
      const id = str(node.node_id);
      if (!id) continue;
      ids.push(id);
      const status = STATUSES.includes(node.status) ? node.status : "offline";
      const card = el("button", "node is-" + status);
      card.type = "button";
      card.setAttribute("aria-pressed", ui.nodeFilter === id ? "true" : "false");
      if (ui.nodeFilter === id) card.classList.add("selected");
      card.addEventListener("click", () => {
        ui.nodeFilter = ui.nodeFilter === id ? "" : id;
        $("node-filter").value = ui.nodeFilter;
        render();
      });

      const head = el("div", "node-head");
      head.appendChild(el("span", "node-id", id));
      head.appendChild(el("span", "node-status st-" + status, status));
      card.appendChild(head);

      const cpu = num(node.cpu_load_pct, 0);
      card.appendChild(meter("CPU", cpu, fmtFixed(cpu, 1) + "%"));
      const ramUsed = num(node.ecc_ram_used_gib, 0);
      const ramTotal = num(node.ecc_ram_total_gib, 0);
      const ramPct = ramTotal > 0 ? (ramUsed / ramTotal) * 100 : 0;
      card.appendChild(meter("RAM", ramPct, fmtFixed(ramUsed, 0) + "/" + fmtFixed(ramTotal, 0) + "G"));
      const tmpfs = num(node.tmpfs_used_pct, 0);
      card.appendChild(meter("tmpfs", tmpfs, fmtFixed(tmpfs, 1) + "%"));

      const foot = el("div", "node-foot");
      foot.appendChild(el("span", null, fmtInt(node.active_microvms) + " vm"));
      const lock = node && typeof node.build_lock === "object" && node.build_lock ? node.build_lock : {};
      const locks = el("span", "locks");
      const used = num(lock.used, 0);
      const max = Math.min(16, num(lock.max, 0));
      for (let i = 0; i < max; i += 1) locks.appendChild(el("span", i < used ? "lock on" : "lock"));
      locks.appendChild(el("span", null, " " + fmtInt(used) + "/" + fmtInt(lock.max)));
      locks.title = "build locks";
      foot.appendChild(locks);
      foot.appendChild(el("span", null, "hb " + fmtClock(node.last_heartbeat_at)));
      card.appendChild(foot);
      card.title = "persist flush " + fmtClock(node.persist_sync_last_flush);
      grid.appendChild(card);
    }
    syncOptions($("node-filter"), ids, "All nodes");
    if (ui.nodeFilter && !ids.includes(ui.nodeFilter)) ui.nodeFilter = "";
    $("node-filter").value = ui.nodeFilter;
    $("node-clear").hidden = !ui.nodeFilter;
  }

  // Frontier panel
  function selectedFrontierProblem(snap) {
    if (ui.problem) return ui.problem;
    const frontier = arr(snap.frontier);
    let best = "";
    let bestT = -Infinity;
    for (const f of frontier) {
      const t = parseTime(f.updated_at);
      if (Number.isFinite(t) && t > bestT) {
        bestT = t;
        best = str(f.problem_id);
      }
    }
    return best || (frontier[0] ? str(frontier[0].problem_id) : "");
  }

  function renderChart(series, nowT) {
    const chart = $("frontier-chart");
    clear(chart);
    const W = Math.max(320, Math.round(chart.clientWidth || 640));
    const H = Math.max(160, Math.round(chart.clientHeight || 220));
    chart.setAttribute("viewBox", "0 0 " + W + " " + H);
    const padL = 56;
    const padR = 10;
    const padT = 10;
    const padB = 22;
    if (!series || series.length === 0) {
      chart.appendChild(svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty-label" }, "no frontier data"));
      return;
    }
    const t0 = series[0].t;
    const t1 = Math.max(nowT, series[series.length - 1].t, t0 + 1000);
    let lo = Infinity;
    let hi = -Infinity;
    for (const p of series) {
      lo = Math.min(lo, p.metric);
      hi = Math.max(hi, p.metric);
    }
    if (hi - lo < 1e-9) {
      const pad = Math.abs(hi) * 0.01 || 1;
      lo -= pad;
      hi += pad;
    } else {
      const pad = (hi - lo) * 0.08;
      lo -= pad;
      hi += pad;
    }
    const x = (t) => padL + ((t - t0) / (t1 - t0)) * (W - padL - padR);
    const y = (v) => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);

    for (let i = 0; i <= 4; i += 1) {
      const v = lo + ((hi - lo) * i) / 4;
      const yy = y(v);
      chart.appendChild(svg("line", { x1: padL, x2: W - padR, y1: yy, y2: yy, class: "grid" }));
      chart.appendChild(svg("text", { x: padL - 6, y: yy + 3, "text-anchor": "end", class: "axis-label" }, v.toFixed(Math.abs(hi - lo) < 10 ? 2 : 1)));
    }
    chart.appendChild(svg("text", { x: padL, y: H - 6, class: "axis-label" }, fmtClock(t0)));
    chart.appendChild(svg("text", { x: W - padR, y: H - 6, "text-anchor": "end", class: "axis-label" }, fmtClock(t1)));

    const parts = [];
    for (let i = 0; i < series.length; i += 1) {
      const p = series[i];
      const px = x(p.t).toFixed(1);
      const py = y(p.metric).toFixed(1);
      if (i === 0) parts.push("M" + px + " " + py);
      else parts.push("H" + px, "V" + py);
    }
    parts.push("H" + x(t1).toFixed(1));
    chart.appendChild(svg("path", { d: parts.join(" "), class: "step" }));
    for (const p of series) {
      const dot = svg("circle", { cx: x(p.t).toFixed(1), cy: y(p.metric).toFixed(1), r: 2.5, class: "pt" });
      dot.appendChild(svg("title", {}, p.contributor + " " + p.metric));
      chart.appendChild(dot);
    }
  }

  function renderFrontier(snap) {
    const pid = selectedFrontierProblem(snap);
    $("frontier-problem").textContent = pid || "-";
    const current = arr(snap.frontier).find((f) => str(f.problem_id) === pid);
    $("holder-metric").textContent = current ? fmtMetric(current.best_metric) : "-";
    $("holder-contributor").textContent = current ? str(current.contributor_id) || "-" : "-";
    $("holder-attempt").textContent = current ? shortId(current.best_attempt_id, 16) : "-";
    $("holder-attempt").title = current ? str(current.best_attempt_id) : "";
    const series = history.get(pid) || [];
    const tip = series[series.length - 1];
    let holderDelta = "-";
    if (current) {
      const tipChange =
        tip && tip.attempt === str(current.best_attempt_id) && tip.metric === num(current.best_metric, NaN)
          ? tip.change
          : NaN;
      const signed = signedChange(tipChange, current.marginal_delta, current.direction);
      holderDelta = Number.isFinite(signed) ? fmtSigned(signed, 3) : fmtFixed(current.marginal_delta, 3);
    }
    $("holder-delta").textContent = holderDelta;
    $("holder-updated").textContent = current ? fmtClock(current.updated_at) : "-";

    const genT = parseTime(snap.generated_at);
    renderChart(series, Number.isFinite(genT) ? genT : Date.now());

    const list = $("advances");
    clear(list);
    const advances = series.filter((p) => p.delta > 0).slice(-MAX_ADVANCES).reverse();
    if (advances.length === 0) {
      list.appendChild(el("li", "none", "no advances observed yet"));
      return;
    }
    for (const p of advances) {
      const li = el("li");
      li.appendChild(el("span", "t", fmtClock(p.t)));
      li.appendChild(el("span", "who", p.contributor));
      const signed = signedChange(p.change, p.delta, p.direction);
      li.appendChild(el("span", "d", Number.isFinite(signed) ? fmtSigned(signed, 3) : fmtFixed(p.delta, 3)));
      li.title = p.attempt;
      list.appendChild(li);
    }
  }

  // Rollouts table
  function verifierClass(line) {
    if (line.startsWith("REJECT") || line.includes("error")) return "v-reject";
    if (line.includes("FRONTIER")) return "v-frontier";
    if (line.startsWith("PASS")) return "v-pass";
    return "";
  }

  function renderRollouts(snap) {
    const body = $("rollout-body");
    clear(body);
    const rows = arr(snap.active_rollouts).filter((r) => {
      if (ui.nodeFilter && str(r.node_id) !== ui.nodeFilter) return false;
      if (ui.phaseFilter && str(r.phase) !== ui.phaseFilter) return false;
      if (ui.problem && str(r.problem_id) !== ui.problem) return false;
      return true;
    });
    for (const r of rows) {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", str(r.rollout_id)));
      tr.appendChild(el("td", "mono", str(r.worker_slot) || str(r.node_id)));
      tr.appendChild(el("td", "mono", str(r.problem_id)));
      tr.appendChild(el("td", "mono", str(r.model_name)));
      const phase = PHASES.includes(r.phase) ? r.phase : "thinking";
      const phaseCell = el("td");
      phaseCell.appendChild(el("span", "phase ph-" + phase, str(r.phase)));
      tr.appendChild(phaseCell);
      tr.appendChild(el("td", "r", fmtDuration(r.elapsed_seconds)));
      tr.appendChild(el("td", "r", fmtInt(r.tokens_used)));
      const line = str(r.latest_verifier_line);
      const vcell = el("td", "verifier", line);
      const vc = verifierClass(line);
      if (vc) vcell.classList.add(vc);
      vcell.title = line;
      tr.appendChild(vcell);
      body.appendChild(tr);
    }
    $("rollout-count").textContent = fmtInt(rows.length) + " shown";
    $("rollout-empty").hidden = rows.length !== 0;
  }

  // Backends table
  function renderBackends(snap) {
    const body = $("backend-body");
    clear(body);
    for (const b of arr(snap.inference_backends)) {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", str(b.backend_name)));
      tr.appendChild(el("td", "r", fmtInt(b.active_requests)));
      tr.appendChild(el("td", "r", fmtInt(b.total_requests)));
      tr.appendChild(el("td", "r", fmtCompact(b.total_prompt_tokens)));
      tr.appendChild(el("td", "r", fmtCompact(b.total_completion_tokens)));
      tr.appendChild(el("td", "r", fmtFixed(b.tokens_per_second, 1)));
      const hit = b.prefix_cache_hit_pct;
      tr.appendChild(el("td", "r", typeof hit === "number" ? fmtFixed(hit, 1) + "%" : "n/a"));
      tr.appendChild(el("td", "r", fmtFixed(b.avg_latency_ms, 0) + " ms"));
      const errs = num(b.error_count, 0);
      tr.appendChild(el("td", errs > 0 ? "r err-pos" : "r", fmtInt(errs)));
      body.appendChild(tr);
    }
  }

  function render() {
    if (!latest) return;
    renderTopbar(latest);
    renderNodes(latest);
    renderFrontier(latest);
    renderRollouts(latest);
    renderBackends(latest);
  }

  function ingest(snap) {
    if (!snap || typeof snap !== "object" || Array.isArray(snap)) return;
    latest = snap;
    ui.lastFrameAt = Date.now();
    recordFrontier(arr(snap.frontier));
    render();
  }

  // Transport: SSE with exponential backoff, polling fallback while disconnected.
  let source = null;
  let backoff = BACKOFF_MIN_MS;
  let reconnectTimer = 0;
  let pollTimer = 0;

  async function pollOnce() {
    try {
      const res = await fetch(STATE_URL, { cache: "no-store", headers: { Accept: "application/json" } });
      if (!res.ok) throw new Error("HTTP " + res.status);
      ingest(await res.json());
      if (ui.conn !== "live") setConn("polling", "stream down, polling every " + POLL_MS / 1000 + "s");
      return true;
    } catch (err) {
      if (ui.conn !== "live") setConn("down", "state unavailable");
      return false;
    }
  }

  function startPolling() {
    if (pollTimer) return;
    pollOnce();
    pollTimer = window.setInterval(pollOnce, POLL_MS);
  }

  function stopPolling() {
    if (pollTimer) window.clearInterval(pollTimer);
    pollTimer = 0;
  }

  function scheduleReconnect() {
    if (reconnectTimer) return;
    const jitter = Math.random() * 0.25 * backoff;
    const delay = Math.min(BACKOFF_MAX_MS, backoff + jitter);
    setConn(ui.conn === "polling" ? "polling" : "reconnecting", "stream retry in " + (delay / 1000).toFixed(1) + "s");
    reconnectTimer = window.setTimeout(() => {
      reconnectTimer = 0;
      connect();
    }, delay);
    backoff = Math.min(BACKOFF_MAX_MS, backoff * 2);
  }

  function connect() {
    if (typeof window.EventSource !== "function") {
      startPolling();
      return;
    }
    if (source) source.close();
    source = new EventSource(EVENTS_URL);
    source.addEventListener("state", (ev) => {
      let snap = null;
      try {
        snap = JSON.parse(ev.data);
      } catch (err) {
        return;
      }
      backoff = BACKOFF_MIN_MS;
      stopPolling();
      setConn("live", "streaming");
      ingest(snap);
    });
    // Idle-stream liveness: the server emits "event: ping" because ":" comments never reach listeners.
    source.addEventListener("ping", () => {
      if (ui.conn === "live") ui.lastFrameAt = Date.now();
    });
    source.addEventListener("error", () => {
      if (source) source.close();
      source = null;
      startPolling();
      scheduleReconnect();
    });
  }

  function watchdog() {
    if (ui.conn === "live" && ui.lastFrameAt && Date.now() - ui.lastFrameAt > STALE_MS) {
      if (source) source.close();
      source = null;
      setConn("reconnecting", "stream stale");
      startPolling();
      scheduleReconnect();
    }
  }

  async function detectMode() {
    try {
      const res = await fetch(HEALTH_URL, { cache: "no-store" });
      if (res.ok) {
        const body = await res.json();
        if (body && body.mode === "demo") ui.mode = "demo";
      }
    } catch (err) {
      // Leave the default mode; the transport will report status.
    }
  }

  function bindControls() {
    $("node-filter").addEventListener("change", (ev) => {
      ui.nodeFilter = ev.target.value;
      render();
    });
    $("phase-filter").addEventListener("change", (ev) => {
      ui.phaseFilter = ev.target.value;
      render();
    });
    $("problem-select").addEventListener("change", (ev) => {
      ui.problem = ev.target.value;
      render();
    });
    $("node-clear").addEventListener("click", () => {
      ui.nodeFilter = "";
      render();
    });
  }

  async function boot() {
    bindControls();
    setConn("wait", "connecting");
    await detectMode();
    await pollOnce();
    connect();
    window.setInterval(watchdog, 5000);
    window.addEventListener("resize", () => {
      if (latest) renderFrontier(latest);
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
