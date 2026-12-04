/* Shared API client, safe HTML escaping, and resilient Chart.js / SVG fallback helpers */

const PALETTE = ["#0b4f6c", "#0f766e", "#b45309", "#334155", "#0284c7", "#7c3aed"];
const chartInstances = {};

export function esc(val) {
  if (val === null || val === undefined) return "";
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function fmtInt(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return Number(n).toLocaleString("en-US");
}

export function fmtUsd(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return "$" + Math.round(Number(n)).toLocaleString("en-US");
}

export async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (${res.status})`);
  }
  return data;
}

export function setBoxLoading(el, message = "Loading data from API...") {
  el.innerHTML = `<div class="status-box">${esc(message)}</div>`;
}

export function setBoxError(el, err) {
  el.innerHTML = `<div class="status-box status-error">Error: ${esc(err.message || err)}</div>`;
}

export function renderBarChart(canvasId, labels, datasets, { horizontal = false, yFormatUsd = false } = {}) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;

  const parent = canvas.parentElement;
  parent.querySelectorAll(".offline-chart").forEach((el) => el.remove());

  if (typeof window.Chart === "undefined") {
    // Offline fallback: clean accessible bar list inside sibling container
    canvas.style.display = "none";
    const maxVal = Math.max(1, ...datasets[0].data.map((v) => Number(v) || 0));
    const rows = labels
      .map((lbl, idx) => {
        const val = Number(datasets[0].data[idx]) || 0;
        const pct = Math.round((val / maxVal) * 100);
        const disp = yFormatUsd ? fmtUsd(val) : fmtInt(val);
        return `<div style="margin-bottom:0.4rem;">
          <div style="display:flex;justify-content:space-between;font-size:0.83rem;">
            <span>${esc(lbl)}</span><span class="mono">${esc(disp)}</span>
          </div>
          <div style="background:#e2e8f0;height:8px;border-radius:4px;">
            <div style="background:#0b4f6c;height:8px;border-radius:4px;width:${pct}%;"></div>
          </div>
        </div>`;
      })
      .join("");
    parent.insertAdjacentHTML("beforeend", `<div class="offline-chart">${rows}</div>`);
    return;
  }

  if (chartInstances[canvasId]) {
    chartInstances[canvasId].destroy();
  }

  const styledDatasets = datasets.map((ds, i) => ({
    backgroundColor: ds.color || PALETTE[i % PALETTE.length],
    borderRadius: 4,
    ...ds,
  }));

  const valueScale = {
    beginAtZero: true,
    ...(yFormatUsd ? { ticks: { callback: (v) => fmtUsd(v) } } : {}),
  };

  chartInstances[canvasId] = new window.Chart(canvas, {
    type: "bar",
    data: { labels, datasets: styledDatasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      indexAxis: horizontal ? "y" : "x",
      plugins: {
        legend: { display: datasets.length > 1 },
      },
      scales: horizontal
        ? { x: valueScale, y: { type: "category" } }
        : { x: { type: "category" }, y: valueScale },
    },
  });
}

