"use strict";
/* Executes the static explorer's explorer.js against a minimal DOM shim.
 *
 * Usage: node explorer_harness.cjs <explorer.js> <frontier.json> [tier ...]
 *
 * Loads the real viewer source in a vm context, fires DOMContentLoaded, feeds
 * it the given data through a stubbed fetch, then clicks each requested tier
 * button and prints one JSON snapshot per render (initial load first). No
 * jsdom: only the DOM surface the viewer uses is implemented.
 */
const fs = require("fs");
const vm = require("vm");

class Node {
  constructor(tag, ns) {
    this.tagName = String(tag).toLowerCase();
    this.namespaceURI = ns || null;
    this.attributes = {};
    this.children = [];
    this.parentNode = null;
    this.listeners = {};
    this.hidden = false;
    this.style = {};
    this.selected = false;
    this._text = "";
  }
  get firstChild() { return this.children[0] || null; }
  get className() { return this.attributes["class"] || ""; }
  set className(v) { this.attributes["class"] = String(v); }
  get value() { return this.attributes.value || ""; }
  get textContent() {
    if (this.tagName === "#text") { return this._text; }
    return this._text + this.children.map(function (c) { return c.textContent; }).join("");
  }
  set textContent(v) {
    this.children.forEach(function (c) { c.parentNode = null; });
    this.children = [];
    this._text = String(v);
  }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; }
  appendChild(c) {
    if (c.parentNode) { c.parentNode.removeChild(c); }
    c.parentNode = this;
    this.children.push(c);
    return c;
  }
  removeChild(c) {
    const i = this.children.indexOf(c);
    if (i < 0) { throw new Error("removeChild: not a child"); }
    this.children.splice(i, 1);
    c.parentNode = null;
    return c;
  }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  dispatch(type, ev) { (this.listeners[type] || []).forEach(function (fn) { fn(ev || { target: this }); }, this); }
  findAll(pred, out) {
    out = out || [];
    this.children.forEach(function (c) {
      if (pred(c)) { out.push(c); }
      c.findAll(pred, out);
    });
    return out;
  }
}

function textNode(text) {
  const n = new Node("#text");
  n._text = String(text);
  return n;
}

const IDS = [
  "title", "status", "problem-select", "tier-all", "tier-verified", "banner", "main",
  "problem-id", "problem-title", "problem-desc", "problem-tags", "kpis", "chart",
  "chart-detail", "credit-contrib", "credit-family", "credit-table", "verdict-bar",
  "verdict-pills", "ledger-table", "foot"
];
const byId = {};
IDS.forEach(function (id) { byId[id] = new Node(id === "problem-select" ? "select" : "div"); });
byId["tier-all"].setAttribute("data-tier", "all");
byId["tier-verified"].setAttribute("data-tier", "verified_oracle");
byId["credit-contrib"].setAttribute("data-group", "contributors");
byId["credit-family"].setAttribute("data-group", "model_families");
byId.banner.hidden = true;

const docListeners = {};
const document = {
  title: "",
  getElementById: function (id) {
    if (!byId[id]) { throw new Error("unknown element id " + id); }
    return byId[id];
  },
  createElement: function (tag) { return new Node(tag); },
  createElementNS: function (ns, tag) { return new Node(tag, ns); },
  createTextNode: textNode,
  addEventListener: function (type, fn) { (docListeners[type] = docListeners[type] || []).push(fn); }
};

const [, , scriptPath, dataPath, ...tiers] = process.argv;
const data = JSON.parse(fs.readFileSync(dataPath, "utf8"));
const context = {
  document: document,
  window: { location: { protocol: "http:" } },
  fetch: function () {
    return Promise.resolve({ ok: true, status: 200, json: function () { return Promise.resolve(data); } });
  },
  console: console
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(scriptPath, "utf8"), context, { filename: "explorer.js" });

function rowsOf(tableId) {
  const tbody = byId[tableId].children.filter(function (c) { return c.tagName === "tbody"; })[0];
  if (!tbody) { return []; }
  return tbody.children
    .filter(function (tr) { return tr.getAttribute("class") !== "empty"; })
    .map(function (tr) { return tr.children.map(function (td) { return td.textContent; }); });
}

function snapshot() {
  const points = byId.chart.findAll(function (n) {
    return n.getAttribute("data-rid") !== null;
  }).map(function (n) {
    return { tag: n.tagName, cls: n.getAttribute("data-base"), receipt_id: n.getAttribute("data-rid") };
  });
  const kpis = byId.kpis.children.map(function (box) {
    return box.children.map(function (c) { return c.textContent; });
  });
  return {
    status: byId.status.textContent,
    banner_hidden: byId.banner.hidden,
    banner: byId.banner.textContent,
    main_hidden: byId.main.hidden,
    kpis: kpis,
    ledger_rows: rowsOf("ledger-table"),
    points: points,
    pills: byId["verdict-pills"].children.map(function (b) { return b.textContent; })
  };
}

(docListeners.DOMContentLoaded || []).forEach(function (fn) { fn(); });
setImmediate(function () {
  const out = [snapshot()];
  tiers.forEach(function (tier) {
    const id = tier === "all" ? "tier-all" : "tier-verified";
    byId[id].dispatch("click");
    out.push(snapshot());
  });
  process.stdout.write(JSON.stringify(out) + "\n");
});
