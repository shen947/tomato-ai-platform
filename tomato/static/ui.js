"use strict";
// Shared by dashboard.html and admin.html.
const $ = id => document.getElementById(id);
// Everything from the API is inserted as text, never as HTML.
function el(tag, props = {}, ...children) {
  const node = document.createElementNS(["svg", "path", "line", "text", "rect", "circle", "g"].includes(tag) ? "http://www.w3.org/2000/svg" : "http://www.w3.org/1999/xhtml", tag);
  for (const [k, v] of Object.entries(props)) k.startsWith("on") ? node.addEventListener(k.slice(2), v) : node.setAttribute(k, v);
  node.append(...children.filter(c => c !== null && c !== undefined).map(c => c instanceof Node ? c : String(c)));
  return node;
}
const count = n => n.toLocaleString("en-IN");
const ms = v => v == null ? "–" : v < 1000 ? Math.round(v) + " ms" : (v / 1000).toFixed(v < 10000 ? 2 : 1) + " s";
const pct = v => v == null ? "–" : (v * 100).toFixed(v > 0 && v < .1 ? 1 : 0) + "%";
const inr = v => v === 0 ? "₹0" : v < .01 ? "₹" + v.toFixed(5) : "₹" + v.toLocaleString("en-IN", {minimumFractionDigits: 2, maximumFractionDigits: v < 1 ? 4 : 2});
const time = (t, withDay) => new Date(t).toLocaleString("en-IN", withDay ? {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"} : {hour: "2-digit", minute: "2-digit"});

function table(target, heads, rows, emptyText) {
  $(target).replaceChildren(rows.length
    ? el("table", {}, el("thead", {}, el("tr", {}, ...heads.map(([h, num]) => el("th", num ? {class: "n", scope: "col"} : {scope: "col"}, h)))), el("tbody", {}, ...rows))
    : el("div", {class: "empty"}, emptyText));
}
const num = v => el("td", {class: "n"}, v);
