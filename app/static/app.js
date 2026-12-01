"use strict";

// Plain JavaScript (no jQuery). Article text comes from an external API, so it is
// always inserted with textContent / createElement, never innerHTML.

const COLORS = { fake: "#dc3545", real: "#198754", uncertain: "#6c757d" };
let sectionChart = null;
let labelChart = null;

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showError(message) {
  const box = $("alert");
  box.textContent = message;
  box.classList.remove("d-none");
}

function clearError() {
  $("alert").classList.add("d-none");
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let data = null;
  try {
    data = await response.json();
  } catch (e) {
    // response had no JSON body
  }
  if (!response.ok) {
    let detail = data && data.detail;
    if (detail && typeof detail !== "string") detail = JSON.stringify(detail);
    throw new Error(detail || "Request failed (HTTP " + response.status + ")");
  }
  return data;
}

function postJson(path, body) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function percent(part, whole) {
  return whole ? Math.round((100 * part) / whole) + "%" : "–";
}

function renderLabelChart(modelLabels) {
  const labels = ["fake", "real", "uncertain"];
  const data = labels.map((l) => modelLabels[l] || 0);
  if (labelChart) {
    labelChart.data.datasets[0].data = data;
    labelChart.update();
    return;
  }
  labelChart = new Chart($("labelChart"), {
    type: "doughnut",
    data: { labels, datasets: [{ data, backgroundColor: labels.map((l) => COLORS[l]) }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } },
  });
}

function renderSectionChart(sections) {
  const rows = sections
    .filter((s) => s.total >= 5)
    .sort((a, b) => b.fake_rate - a.fake_rate)
    .slice(0, 12);
  const labels = rows.map((s) => s.section + " (n=" + s.total + ")");
  const data = rows.map((s) => Math.round(s.fake_rate * 100));
  if (sectionChart) {
    sectionChart.data.labels = labels;
    sectionChart.data.datasets[0].data = data;
    sectionChart.update();
    return;
  }
  sectionChart = new Chart($("sectionChart"), {
    type: "bar",
    data: { labels, datasets: [{ label: "% labelled fake by the model", data, backgroundColor: COLORS.fake }] },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: { x: { min: 0, max: 100, title: { display: true, text: "% labelled fake" } } },
      plugins: { legend: { display: false } },
    },
  });
}

async function loadStats() {
  const stats = await api("/stats");
  $("statTotal").textContent = stats.total;
  $("statReviewed").textContent = stats.reviewed;
  $("statFake").textContent = percent(stats.model_labels.fake || 0, stats.total);
  $("statAgree").textContent =
    stats.agreement_rate === null ? "–" : Math.round(stats.agreement_rate * 100) + "%";
  if (typeof Chart === "undefined") {
    showError("Charts could not load (Chart.js is fetched from a CDN, so check your internet connection).");
    return;
  }
  renderLabelChart(stats.model_labels);
  renderSectionChart(stats.by_section);
}

function badge(text, color) {
  return el("span", "badge text-bg-" + color + " me-1", text);
}

function renderArticle(a) {
  const item = el("div", "list-group-item");
  const row = el("div", "d-flex justify-content-between align-items-start gap-3");
  const left = el("div");

  const title = el("a", "fw-semibold text-decoration-none", a.title);
  if (typeof a.url === "string" && a.url.startsWith("https://")) {
    title.href = a.url;
    title.target = "_blank";
    title.rel = "noopener noreferrer";
  }
  left.append(title);

  const meta = el("div", "small text-muted mt-1");
  meta.append(badge(a.section || "unknown", "secondary"));
  const modelColor = { fake: "danger", real: "success", uncertain: "secondary" }[a.model_label] || "secondary";
  meta.append(badge("model: " + a.model_label, modelColor));
  meta.append(el("span", "me-1", "P(real) " + a.prob_real.toFixed(2)));
  if (a.human_label) {
    meta.append(badge("you: " + a.human_label, a.human_label === "real" ? "success" : "danger"));
  }
  left.append(meta);

  const buttons = el("div", "btn-group btn-group-sm flex-shrink-0");
  [["real", "Real", "outline-success"], ["fake", "Fake", "outline-danger"]].forEach(([label, text, style]) => {
    const button = el("button", "btn btn-" + style, text);
    button.type = "button";
    button.addEventListener("click", () => setLabel(a.id, label));
    buttons.append(button);
  });

  row.append(left, buttons);
  item.append(row);
  return item;
}

async function loadArticles() {
  const filter = $("filter").value;
  const query = new URLSearchParams({ limit: "50" });
  if (filter === "unreviewed") query.set("reviewed", "false");
  if (filter === "reviewed") query.set("reviewed", "true");
  const articles = await api("/articles?" + query.toString());
  const list = $("articles");
  list.replaceChildren();
  if (!articles.length) {
    list.append(el("div", "list-group-item text-muted", "No articles here yet."));
    return;
  }
  articles.forEach((a) => list.append(renderArticle(a)));
}

async function refresh() {
  try {
    clearError();
    await Promise.all([loadStats(), loadArticles()]);
  } catch (error) {
    showError(error.message);
  }
}

async function setLabel(id, label) {
  try {
    await postJson("/articles/" + id + "/label", { label });
    await refresh();
  } catch (error) {
    showError(error.message);
  }
}

async function onIngest(event) {
  event.preventDefault();
  const button = $("ingestButton");
  const status = $("ingestStatus");
  button.disabled = true;
  status.textContent = "Fetching and scoring...";
  try {
    clearError();
    const result = await postJson("/ingest", {
      query: $("query").value.trim(),
      limit: parseInt($("limit").value, 10),
    });
    status.textContent =
      "Fetched " + result.fetched + ", added " + result.added +
      ", already stored " + result.duplicates + ", too short " + result.too_short + ".";
    await refresh();
  } catch (error) {
    status.textContent = "";
    showError(error.message);
  } finally {
    button.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("ingestForm").addEventListener("submit", onIngest);
  $("filter").addEventListener("change", refresh);
  refresh();
});
