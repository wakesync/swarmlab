/* SwarmLab static frontier explorer.
 * Read-only. Loads ./data/frontier.json and renders it with DOM APIs only:
 * createElement, createElementNS, textContent, and setAttribute.
 */
(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";
  /* Must equal static_export.SCHEMA_VERSION. The exporter checks this line and
   * refuses to write a bundle whose viewer and data disagree. */
  var EXPECTED_SCHEMA_VERSION = 2;
  var VERDICT_LABEL = {
    pass: "PASS",
    fail: "FAIL",
    error: "ERROR",
    timeout: "TIMEOUT",
    rejected_hostile: "REJECTED_HOSTILE",
    rejected_vacuous: "REJECTED_VACUOUS"
  };

  var state = {
    data: null,
    problemIndex: 0,
    tier: "all",
    creditGroup: "contributors",
    verdictFilter: "all",
    selected: null
  };

  function $(id) { return document.getElementById(id); }

  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) { node.setAttribute(key, String(attrs[key])); });
    }
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    return node;
  }

  function svg(tag, attrs, text) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) { node.setAttribute(key, String(attrs[key])); });
    }
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    return node;
  }

  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }

  function fmt(value, digits) {
    if (value === null || value === undefined) { return "n/a"; }
    if (typeof value !== "number" || !isFinite(value)) { return String(value); }
    var abs = Math.abs(value);
    if (abs !== 0 && (abs >= 1e6 || abs < 1e-4)) { return value.toExponential(3); }
    return value.toFixed(digits === undefined ? 4 : digits).replace(/\.?0+$/, function (m) {
      return m.indexOf(".") === 0 ? "" : m;
    });
  }

  function short(id) { return id ? String(id).slice(0, 10) : "n/a"; }

  function showBanner(message, detail) {
    var banner = $("banner");
    clear(banner);
    banner.appendChild(el("strong", null, message));
    if (detail) {
      banner.appendChild(document.createTextNode(" "));
      banner.appendChild(el("code", null, detail));
    }
    banner.hidden = false;
  }

  function problem() { return state.data.problems[state.problemIndex]; }
  function tierView() { return problem().tiers[state.tier]; }

  /* Receipts visible in the active trust tier. Every verdict count, pill,
   * breakdown, negative KPI, and ledger row derives from this one list so
   * switching between All Receipts and E4 Verified stays consistent. */
  function rowsForTier() {
    var p = problem();
    if (state.tier === "verified_oracle") {
      return p.rows.filter(function (r) { return r.is_verified_oracle === true; });
    }
    return p.rows;
  }

  function tierStats() {
    var rows = rowsForTier();
    var negativeSet = state.data.negative_verdicts;
    var counts = {};
    state.data.verdicts.forEach(function (v) { counts[v] = 0; });
    var negative = 0;
    rows.forEach(function (r) {
      counts[r.verdict] = (counts[r.verdict] || 0) + 1;
      if (negativeSet.indexOf(r.verdict) >= 0) { negative += 1; }
    });
    return { rows: rows, counts: counts, negative: negative, total: rows.length };
  }

  function setStatus(data) {
    var badge = $("status");
    var v = data.verification || {};
    if (v.invariants_ok && v.determinism_verified) {
      badge.className = "badge badge-ok";
      badge.textContent = "LEDGER VERIFIED";
      badge.setAttribute(
        "title",
        "invariants ok, frontier determinism verified (" + v.determinism_permutations +
          " permutations); problems " + (v.problems_checked || []).length +
          ", attempts " + v.attempts_checked + ", receipts " + v.receipts_checked +
          ", trajectories " + v.trajectories_checked
      );
    } else {
      badge.className = "badge badge-bad";
      badge.textContent = "UNVERIFIED";
    }
  }

  function renderSelectors() {
    var select = $("problem-select");
    clear(select);
    state.data.problems.forEach(function (p, i) {
      var opt = el("option", { value: i }, p.problem_id);
      if (i === state.problemIndex) { opt.selected = true; }
      select.appendChild(opt);
    });
    ["tier-all", "tier-verified"].forEach(function (id) {
      var b = $(id);
      b.setAttribute("aria-selected", b.getAttribute("data-tier") === state.tier ? "true" : "false");
    });
    ["credit-contrib", "credit-family"].forEach(function (id) {
      var b = $(id);
      b.setAttribute("aria-selected", b.getAttribute("data-group") === state.creditGroup ? "true" : "false");
    });
  }

  function renderHead() {
    var p = problem();
    $("problem-id").textContent = p.problem_id + " / " + p.metric_key + " / " + p.direction.toUpperCase();
    $("problem-title").textContent = p.title;
    $("problem-desc").textContent = p.description || "";
    var tags = $("problem-tags");
    clear(tags);
    (p.tags || []).forEach(function (t) { tags.appendChild(el("span", { "class": "tag" }, t)); });
  }

  function kpi(label, value, sub, cls) {
    var box = el("div", { "class": "kpi" + (cls ? " " + cls : "") });
    box.appendChild(el("div", { "class": "kpi-label" }, label));
    box.appendChild(el("div", { "class": "kpi-value" }, value));
    var subNode = el("div", { "class": "kpi-sub" });
    if (Array.isArray(sub)) {
      sub.forEach(function (part) {
        if (typeof part === "string") { subNode.appendChild(document.createTextNode(part)); }
        else { subNode.appendChild(el("span", { "class": part.cls }, part.text)); }
      });
    } else if (sub) {
      subNode.textContent = sub;
    }
    box.appendChild(subNode);
    return box;
  }

  function renderKpis() {
    var p = problem();
    var t = tierView();
    var root = $("kpis");
    clear(root);
    var dir = p.direction === "minimize" ? "MINIMIZE" : "MAXIMIZE";
    var sub = [dir];
    if (t.best_metric !== null && p.baseline_metric !== null) {
      var improvement = p.direction === "minimize"
        ? p.baseline_metric - t.best_metric
        : t.best_metric - p.baseline_metric;
      sub.push("  baseline " + fmt(p.baseline_metric) + "  ");
      sub.push({ cls: improvement > 0 ? "up" : "down", text: (improvement >= 0 ? "+" : "") + fmt(improvement) });
    } else if (p.baseline_metric === null) {
      sub.push("  no baseline");
    }
    root.appendChild(kpi("Best metric", fmt(t.best_metric), sub));
    /* verified_oracle_passes is tier-independent: attempts with at least one
     * verified oracle PASS. It reads the same in both tiers. */
    root.appendChild(kpi(
      "Verified oracle E4 attempts",
      String(t.verified_oracle_passes),
      "with an E4 PASS; " + t.passed_attempts + " passed in this tier",
      "ok"
    ));
    var stats = tierStats();
    root.appendChild(kpi("Total attempts", String(t.total_attempts), stats.total + " receipts"));
    var neg = stats.negative;
    var counts = stats.counts;
    root.appendChild(kpi(
      "Negative / rejected",
      String(neg),
      "F " + counts.fail + "  RV " + counts.rejected_vacuous + "  RH " + counts.rejected_hostile +
        "  TO " + counts.timeout + "  ER " + counts.error,
      neg > 0 ? "bad" : ""
    ));
    root.appendChild(kpi(
      "Active contributors",
      String(t.contributors.length),
      t.model_families.length + " model families"
    ));
  }

  function selectPoint(point, nodes) {
    state.selected = point ? point.receipt_id : null;
    nodes.forEach(function (n) {
      var cls = n.getAttribute("data-base");
      n.setAttribute("class", cls + (n.getAttribute("data-rid") === state.selected ? " sel" : ""));
    });
    var detail = $("chart-detail");
    clear(detail);
    if (!point) {
      detail.textContent = "hover or select a point to inspect its receipt";
      return;
    }
    var pairs = [
      ["metric", fmt(point.metric_value)],
      ["delta", fmt(point.marginal_delta)],
      ["advance", point.frontier_advance ? "yes" : "no (0.0 credit)"],
      ["evidence", "E" + point.evidence_level + " " + point.evidence_name],
      ["sandbox", point.sandbox_kind],
      ["contributor", point.contributor_id],
      ["family", point.model_family],
      ["receipt", short(point.receipt_id)],
      ["verified", point.verified_at]
    ];
    pairs.forEach(function (pair) {
      var span = el("span", null, pair[0] + " ");
      span.appendChild(el("b", null, pair[1]));
      detail.appendChild(span);
    });
  }

  function renderChart() {
    var p = problem();
    var t = tierView();
    var wrap = $("chart");
    clear(wrap);
    var W = 960, H = 300, L = 64, R = 20, T = 16, B = 34;
    var root = svg("svg", { viewBox: "0 0 " + W + " " + H, preserveAspectRatio: "none", role: "img", "aria-label": "frontier progression" });
    wrap.appendChild(root);
    var points = t.points.slice();
    if (!points.length) {
      root.appendChild(svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle", "class": "empty" },
        state.tier === "verified_oracle" ? "no verified oracle E4 passes for this problem yet" : "no passing receipts for this problem yet"));
      selectPoint(null, []);
      return;
    }
    var times = points.map(function (pt) { return Date.parse(pt.verified_at); });
    var values = points.map(function (pt) { return pt.metric_value; });
    if (p.baseline_metric !== null) { values.push(p.baseline_metric); }
    var tMin = Math.min.apply(null, times), tMax = Math.max.apply(null, times);
    if (tMax === tMin) { tMin -= 60000; tMax += 60000; }
    var vMin = Math.min.apply(null, values), vMax = Math.max.apply(null, values);
    if (vMax === vMin) { vMin -= 1; vMax += 1; }
    var pad = (vMax - vMin) * 0.08;
    vMin -= pad; vMax += pad;
    function x(ts) { return L + (ts - tMin) / (tMax - tMin) * (W - L - R); }
    function y(v) { return T + (1 - (v - vMin) / (vMax - vMin)) * (H - T - B); }

    for (var i = 0; i <= 4; i++) {
      var gv = vMin + (vMax - vMin) * i / 4;
      root.appendChild(svg("line", { x1: L, x2: W - R, y1: y(gv), y2: y(gv), "class": "gridline" }));
      root.appendChild(svg("text", { x: L - 8, y: y(gv) + 3, "text-anchor": "end", "class": "tick" }, fmt(gv, 3)));
    }
    root.appendChild(svg("line", { x1: L, x2: L, y1: T, y2: H - B, "class": "axis" }));
    root.appendChild(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, "class": "axis" }));
    [tMin, (tMin + tMax) / 2, tMax].forEach(function (ts, idx) {
      var label = new Date(ts).toISOString().slice(0, 16).replace("T", " ");
      root.appendChild(svg("text", { x: x(ts), y: H - 12, "text-anchor": idx === 0 ? "start" : idx === 2 ? "end" : "middle", "class": "tick" }, label + "Z"));
    });

    if (p.baseline_metric !== null) {
      root.appendChild(svg("line", { x1: L, x2: W - R, y1: y(p.baseline_metric), y2: y(p.baseline_metric), "class": "baseline" }));
      root.appendChild(svg("text", { x: W - R - 4, y: y(p.baseline_metric) - 5, "text-anchor": "end", "class": "tick" }, "baseline " + fmt(p.baseline_metric)));
    }

    var best = p.baseline_metric;
    var d = "";
    var startX = L;
    points.forEach(function (pt, idx) {
      var px = x(times[idx]);
      if (best === null) {
        best = pt.metric_value;
        d = "M" + px + " " + y(best);
        return;
      }
      if (d === "") { d = "M" + startX + " " + y(best); }
      var improves = p.direction === "minimize" ? pt.metric_value < best : pt.metric_value > best;
      if (improves) {
        d += " H" + px + " V" + y(pt.metric_value);
        best = pt.metric_value;
      }
    });
    if (d !== "") {
      d += " H" + (W - R);
      root.appendChild(svg("path", { d: d, "class": "frontier" }));
    }

    var nodes = [];
    points.forEach(function (pt, idx) {
      var e4 = pt.is_verified_oracle === true;
      var base = "pt " + (e4 ? "pt-e4" : "pt-lim") + (pt.frontier_advance ? " adv" : "");
      var px = x(times[idx]), py = y(pt.metric_value);
      var node = e4
        ? svg("circle", { cx: px, cy: py, r: 5 })
        : svg("rect", { x: px - 4, y: py - 4, width: 8, height: 8, transform: "rotate(45 " + px + " " + py + ")" });
      node.setAttribute("class", base);
      node.setAttribute("data-base", base);
      node.setAttribute("data-rid", pt.receipt_id);
      node.setAttribute("tabindex", "0");
      node.appendChild(svg("title", null, fmt(pt.metric_value) + " by " + pt.contributor_id + " (E" + pt.evidence_level + ")"));
      node.addEventListener("mouseenter", function () { selectPoint(pt, nodes); });
      node.addEventListener("focus", function () { selectPoint(pt, nodes); });
      node.addEventListener("click", function () { selectPoint(pt, nodes); });
      nodes.push(node);
      root.appendChild(node);
    });
    var keep = points.filter(function (pt) { return pt.receipt_id === state.selected; })[0];
    selectPoint(keep || null, nodes);
  }

  function headerRow(table, cols) {
    var thead = el("thead");
    var tr = el("tr");
    cols.forEach(function (c) { tr.appendChild(el("th", c.num ? { "class": "num" } : null, c.label)); });
    thead.appendChild(tr);
    table.appendChild(thead);
  }

  function emptyRow(tbody, span, text) {
    var tr = el("tr", { "class": "empty" });
    tr.appendChild(el("td", { colspan: span }, text));
    tbody.appendChild(tr);
  }

  function renderCredit() {
    var t = tierView();
    var table = $("credit-table");
    clear(table);
    var byFamily = state.creditGroup === "model_families";
    var cols = [
      { label: "#" },
      { label: byFamily ? "model family" : "contributor" },
      { label: "marginal delta", num: true },
      { label: "advances", num: true },
      { label: "passed", num: true },
      { label: "zero-credit passes", num: true },
      { label: "attempts", num: true }
    ];
    if (byFamily) { cols.push({ label: "contributors", num: true }); }
    headerRow(table, cols);
    var tbody = el("tbody");
    var rows = byFamily ? t.model_families : t.contributors;
    if (!rows.length) { emptyRow(tbody, cols.length, "no attempts in this trust tier"); }
    rows.forEach(function (r, idx) {
      var tr = el("tr");
      tr.appendChild(el("td", { "class": "num muted" }, idx + 1));
      tr.appendChild(el("td", { "class": "id" }, byFamily ? r.model_family : r.contributor_id));
      tr.appendChild(el("td", { "class": "num" + (r.total_marginal_delta === 0 ? " muted" : "") }, fmt(r.total_marginal_delta)));
      tr.appendChild(el("td", { "class": "num" }, r.frontier_advances));
      tr.appendChild(el("td", { "class": "num" }, r.passed_attempts));
      var z = el("td", { "class": "num" + (r.zero_credit_passes > 0 ? " zero" : " muted") },
        r.zero_credit_passes > 0 ? r.zero_credit_passes + " (0.0 credit)" : "0");
      if (r.zero_credit_passes > 0) { z.setAttribute("title", "copied, duplicate, or non-improving passes earn 0.0"); }
      tr.appendChild(z);
      tr.appendChild(el("td", { "class": "num" }, r.total_attempts));
      if (byFamily) { tr.appendChild(el("td", { "class": "num" }, r.contributors)); }
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
  }

  function renderVerdicts() {
    var verdicts = state.data.verdicts;
    var stats = tierStats();
    var counts = stats.counts;
    var total = stats.total;
    var bar = $("verdict-bar");
    clear(bar);
    verdicts.forEach(function (v) {
      if (!counts[v]) { return; }
      var seg = el("span", { "class": "seg-" + v, title: VERDICT_LABEL[v] + " " + counts[v] });
      seg.style.width = (counts[v] / total * 100) + "%";
      bar.appendChild(seg);
    });
    var pills = $("verdict-pills");
    clear(pills);
    var options = ["all", "negative"].concat(verdicts);
    options.forEach(function (v) {
      var label = v === "all" ? "ALL" : v === "negative" ? "NEGATIVE" : VERDICT_LABEL[v];
      var n = v === "all" ? total : v === "negative" ? stats.negative : (counts[v] || 0);
      var b = el("button", { type: "button", "class": "pill", "aria-pressed": state.verdictFilter === v ? "true" : "false" }, label);
      b.appendChild(el("span", { "class": "count" }, n));
      b.addEventListener("click", function () { state.verdictFilter = v; renderVerdicts(); renderLedger(); });
      pills.appendChild(b);
    });
  }

  function trustCell(r) {
    var td = el("td");
    var box = el("div", { "class": "trust" });
    box.appendChild(el("span", { "class": "ev ev-" + r.evidence_level }, "E" + r.evidence_level + " " + r.evidence_name));
    box.appendChild(el("span", { "class": r.security_acceptance ? "sa-yes" : "sa-no" },
      (r.security_acceptance ? "security_acceptance \u2713 " : "no security_acceptance ") + r.sandbox_kind));
    if (r.allow_unsandboxed_reason) {
      box.appendChild(el("span", { "class": "sa-no", title: r.allow_unsandboxed_reason }, "unsandboxed: " + r.allow_unsandboxed_reason));
    }
    td.appendChild(box);
    return td;
  }

  function renderLedger() {
    var negative = state.data.negative_verdicts;
    var rows = rowsForTier().filter(function (r) {
      if (state.verdictFilter === "all") { return true; }
      if (state.verdictFilter === "negative") { return negative.indexOf(r.verdict) >= 0; }
      return r.verdict === state.verdictFilter;
    });
    var table = $("ledger-table");
    clear(table);
    var cols = [
      { label: "verified" }, { label: "verdict" }, { label: "metric", num: true },
      { label: "delta", num: true }, { label: "trust" }, { label: "contributor / model" },
      { label: "receipt / attempt" }, { label: "hypothesis / failure" }, { label: "changed paths" },
      { label: "sec", num: true }
    ];
    headerRow(table, cols);
    var tbody = el("tbody");
    if (!rows.length) { emptyRow(tbody, cols.length, "no receipts match this filter"); }
    rows.forEach(function (r) {
      var tr = el("tr");
      tr.appendChild(el("td", { "class": "id" }, r.verified_at.replace("T", " ").replace("Z", "")));
      var vtd = el("td");
      vtd.appendChild(el("span", { "class": "v v-" + r.verdict }, VERDICT_LABEL[r.verdict] || r.verdict));
      tr.appendChild(vtd);
      tr.appendChild(el("td", { "class": "num" }, fmt(r.metric_value)));
      var delta = state.tier === "verified_oracle" ? r.marginal_delta_verified : r.marginal_delta;
      tr.appendChild(el("td", { "class": "num" + (delta > 0 ? "" : " muted") }, delta > 0 ? "+" + fmt(delta) : "0.0"));
      tr.appendChild(trustCell(r));
      var who = el("td", { "class": "id" }, r.contributor_id);
      who.appendChild(el("br"));
      who.appendChild(document.createTextNode(r.model_family + " / " + r.model_name + " (" + r.inference_mode + ")"));
      tr.appendChild(who);
      var ids = el("td", { "class": "id", title: r.receipt_id + " / " + r.attempt_id }, short(r.receipt_id));
      ids.appendChild(el("br"));
      ids.appendChild(document.createTextNode(short(r.attempt_id) + (r.parent_attempt_id ? " \u2190 " + short(r.parent_attempt_id) : "")));
      tr.appendChild(ids);
      var reason = el("td", { "class": "reason" }, r.hypothesis);
      if (r.failure_reason) {
        reason.appendChild(el("br"));
        reason.appendChild(el("span", { "class": "v v-" + r.verdict }, r.failure_reason));
      }
      tr.appendChild(reason);
      tr.appendChild(el("td", { "class": "paths" }, (r.changed_paths || []).join(", ") || "none"));
      tr.appendChild(el("td", { "class": "num muted" }, fmt(r.duration_seconds, 2)));
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
  }

  function renderFoot() {
    var foot = $("foot");
    clear(foot);
    var v = state.data.verification;
    var g = state.data.global;
    [
      "schema v" + state.data.schema_version,
      "invariants_ok " + v.invariants_ok,
      "determinism_verified " + v.determinism_verified,
      "problems " + v.problems_checked.length,
      "attempts " + v.attempts_checked,
      "receipts " + v.receipts_checked,
      "trajectories " + v.trajectories_checked,
      "contributors " + g.contributors,
      "negative results " + g.negative_results
    ].forEach(function (s) { foot.appendChild(el("span", null, s)); });
  }

  function render() {
    renderSelectors();
    renderHead();
    renderKpis();
    renderChart();
    renderCredit();
    renderVerdicts();
    renderLedger();
    renderFoot();
  }

  function wire() {
    $("problem-select").addEventListener("change", function (ev) {
      state.problemIndex = Number(ev.target.value) || 0;
      state.selected = null;
      state.verdictFilter = "all";
      render();
    });
    ["tier-all", "tier-verified"].forEach(function (id) {
      $(id).addEventListener("click", function () {
        state.tier = $(id).getAttribute("data-tier");
        state.selected = null;
        render();
      });
    });
    ["credit-contrib", "credit-family"].forEach(function (id) {
      $(id).addEventListener("click", function () {
        state.creditGroup = $(id).getAttribute("data-group");
        renderSelectors();
        renderCredit();
      });
    });
  }

  /* Refuse, never partially render, data from another exporter version. Older
   * data lacks is_verified_oracle and carries a verified tier computed by
   * security acceptance alone, so its credit cannot be repaired client side. */
  function refuseVersion(found) {
    var badge = $("status");
    badge.className = "badge badge-bad";
    badge.textContent = "VERSION MISMATCH";
    $("main").hidden = true;
    showBanner(
      "This viewer needs frontier data schema v" + EXPECTED_SCHEMA_VERSION + " but loaded " +
        (typeof found === "number" ? "v" + found : "data with no schema version") +
        ". Re-export the bundle with the current exporter, or hard-refresh this page to drop a cached viewer.",
      "schema_version " + String(found)
    );
  }

  function start(data) {
    if (!data || typeof data !== "object") { throw new Error("malformed frontier.json"); }
    if (data.schema_version !== EXPECTED_SCHEMA_VERSION) {
      refuseVersion(data.schema_version);
      return;
    }
    if (!Array.isArray(data.problems)) { throw new Error("malformed frontier.json"); }
    state.data = data;
    state.tier = data.default_trust_tier === "verified_oracle" ? "verified_oracle" : "all";
    if (data.title) {
      $("title").textContent = data.title;
      document.title = data.title;
    }
    setStatus(data);
    if (!data.problems.length) {
      $("main").hidden = true;
      showBanner("This ledger has no problems to display.", null);
      return;
    }
    wire();
    render();
  }

  function fail(err) {
    var badge = $("status");
    badge.className = "badge badge-bad";
    badge.textContent = "DATA UNAVAILABLE";
    $("main").hidden = true;
    var hint = window.location.protocol === "file:"
      ? "Browsers block local file reads. Serve this folder over HTTP, for example: python3 -m http.server"
      : "Could not load ./data/frontier.json.";
    showBanner(hint, err && err.message ? err.message : null);
  }

  document.addEventListener("DOMContentLoaded", function () {
    fetch("./data/frontier.json", { cache: "no-cache", credentials: "same-origin" })
      .then(function (res) {
        if (!res.ok) { throw new Error("HTTP " + res.status); }
        return res.json();
      })
      .then(start)
      .catch(fail);
  });
})();
