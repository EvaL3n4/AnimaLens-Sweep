// animalens-sweep — curve + axis editor for "Self-Refine+ Parameter Sweep".
//
// Two things live on this node that are unreadable as raw widgets:
//
//   * the two axes — comma-separated STRINGs listing the grid's values;
//   * the two curves — JSON control points describing what the sampler does at
//     every denoising step (`[[0,0],[0.08,0],...]`).
//
// This panel draws the curves in the units of one selected grid cell, so
// "p=1.5 sub=4" becomes "4 model evals at step 3, perturb 1.5 at step 0". The
// widgets stay the source of truth: every edit writes them back, so workflow
// JSON, the API prompt, and dispatch to Modal are untouched. Nothing here runs
// at prompt time.
//
// Loaded via sweep_panel.js (the version-busting stub) from ./js/ so ComfyUI
// does not also import this file as its own extension.

import { app } from "../../../scripts/app.js";

const NODE_NAME = "AnimaLensSelfRefineSweep";
const MAX_TILES = 64;

// The panel fills the node's spare height, but never beyond this ceiling. A
// computeSize that grows with node.size is a feedback loop: LiteGraph lays the
// widget out, the node grows to fit, the widget asks for more, forever. The
// hard cap makes that converge.
const MIN_PANEL_H = 300;
const MAX_PANEL_H = 560;

// Near-mono base, single warm accent.
const INK = "#d7d7de";
const DIM = "#8f8f9e";
const GRID = "#2b2b34";
const ACCENT = "#e8a15c";
const ACCENT_SOFT = "rgba(232,161,92,0.20)";
const BAD = "#ff8f8f";

const AXES = [
  {
    widget: "perturb_values",
    label: "Perturb strength (X)",
    min: 0,
    max: 3,
    step: 0.05,
    int: false,
  },
  {
    widget: "substeps_values",
    label: "Max substeps (Y)",
    min: 0,
    max: 20,
    step: 1,
    int: true,
  },
];

// Mirrors the presets the upstream node ships, so a sweep's curve means the
// same thing as the node's own editor.
const SUBSTEPS_PRESETS = {
  Paper: [[0, 0], [0.08, 0], [0.1, 1], [0.28, 1], [0.32, 0.34], [0.7, 0.34], [0.74, 0], [1, 0]],
  Early: [[0, 1], [0.35, 1], [0.5, 0], [1, 0]],
  Mid: [[0, 0], [0.15, 0], [0.35, 1], [0.65, 1], [0.85, 0], [1, 0]],
  Flat: [[0, 0.5], [1, 0.5]],
  Zero: [[0, 0], [1, 0]],
};

const PERTURB_PRESETS = {
  Full: [[0, 1], [1, 1]],
  Decay: [[0, 1], [0.4, 0.85], [0.8, 0.35], [1, 0.1]],
  Bell: [[0, 0.2], [0.35, 1], [0.65, 1], [1, 0.15]],
  Ramp: [[0, 0.2], [1, 1]],
  Zero: [[0, 0], [1, 0]],
};

const CURVES = [
  {
    widget: "substeps_curve",
    title: "Substeps per step",
    presets: SUBSTEPS_PRESETS,
    kind: "substeps",
  },
  {
    widget: "perturb_curve",
    title: "Perturb strength per step",
    presets: PERTURB_PRESETS,
    kind: "perturb",
  },
];

const CSS = `
.as-panel {
  display: flex; flex-direction: column; gap: 6px;
  padding: 8px; box-sizing: border-box; height: 100%;
  font: 11px/1.3 system-ui, sans-serif; color: ${INK};
  background: #17171b; border-radius: 6px; overflow: hidden;
}
.as-head { display: flex; align-items: center; gap: 6px; flex: 0 0 auto; }
.as-summary { flex: 1; font-weight: 600; color: #e8e8ef; }
.as-summary.as-bad { color: ${BAD}; }
.as-panel select {
  background: #232329; color: ${INK}; border: 1px solid #33333c;
  border-radius: 4px; font: inherit; padding: 1px 3px; max-width: 96px;
}
.as-panel button {
  background: #26262e; color: ${INK}; border: 1px solid #3a3a45;
  border-radius: 4px; font: inherit; padding: 1px 6px; cursor: pointer;
}
.as-panel button:hover { background: #32323c; }
.as-panel button:disabled { opacity: .4; cursor: default; }
.as-axis { display: flex; flex-direction: column; gap: 3px; flex: 0 0 auto; }
.as-axis-title, .as-plot-title {
  color: ${DIM}; text-transform: uppercase; letter-spacing: .04em; font-size: 9px;
}
.as-chips { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.as-chip {
  display: flex; align-items: center; gap: 2px;
  background: #23232b; border: 1px solid #363642; border-radius: 5px; padding: 1px 2px;
}
.as-chip.as-invalid { border-color: #b45454; }
.as-chip input {
  width: 44px; background: transparent; border: 0; color: #e8e8ef;
  font: inherit; text-align: center; outline: none; -moz-appearance: textfield;
}
.as-chip input::-webkit-outer-spin-button,
.as-chip input::-webkit-inner-spin-button { -webkit-appearance: none; margin: 0; }
.as-chip button { border: 0; background: transparent; color: #78788a; padding: 0 3px; }
.as-chip button:hover { color: #ff9a9a; background: transparent; }
.as-add {
  border: 1px dashed #3f3f4c !important; color: ${DIM} !important;
  border-radius: 5px; padding: 1px 8px !important;
}
.as-plot { display: flex; flex-direction: column; gap: 3px; flex: 1 1 0; min-height: 92px; }
.as-plot-head { display: flex; align-items: center; gap: 4px; }
.as-plot-head span { flex: 1; }
/* The canvas is absolutely positioned so its intrinsic size can never feed
   back into the flex layout (a canvas whose width attribute drives its own
   flex basis is a resize loop). */
.as-canvas-box { position: relative; flex: 1 1 0; min-height: 60px; }
.as-canvas-box canvas {
  position: absolute; inset: 0; width: 100%; height: 100%; display: block;
  background: #131317; border: 1px solid #272730; border-radius: 5px;
  touch-action: none; cursor: crosshair;
}
.as-presets { display: flex; flex-wrap: wrap; gap: 3px; }
.as-presets button { padding: 0 5px; font-size: 9px; }
`;

function injectCSS() {
  if (document.getElementById("as-panel-css")) return;
  const style = document.createElement("style");
  style.id = "as-panel-css";
  style.textContent = CSS;
  document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// Curve math — must match sampler.py's parse_curve_points/evaluate_curve.
// ---------------------------------------------------------------------------

function parseCurve(text) {
  let raw;
  try {
    raw = JSON.parse(text);
  } catch {
    raw = null;
  }
  const points = [];
  if (Array.isArray(raw)) {
    for (const item of raw) {
      if (!Array.isArray(item) || item.length < 2) continue;
      const x = clamp(Number(item[0]), 0, 1);
      const y = clamp(Number(item[1]), 0, 1);
      if (Number.isFinite(x) && Number.isFinite(y)) points.push([x, y]);
    }
  }
  if (!points.length) return [[0, 1], [1, 1]];
  points.sort((a, b) => a[0] - b[0]);
  const dedup = [];
  for (const point of points) {
    if (dedup.length && Math.abs(dedup[dedup.length - 1][0] - point[0]) < 1e-6) {
      dedup[dedup.length - 1] = point;
    } else {
      dedup.push(point);
    }
  }
  return dedup;
}

function formatCurve(points) {
  return JSON.stringify(
    points.map(([x, y]) => [round3(x), round3(y)])
  );
}

function round3(value) {
  return Number(Number(value).toFixed(3));
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function evalCurve(points, t) {
  if (points.length === 1) return points[0][1];
  if (t <= points[0][0]) return points[0][1];
  if (t >= points[points.length - 1][0]) return points[points.length - 1][1];
  let i = points.length - 2;
  for (let k = 0; k < points.length - 1; k += 1) {
    if (points[k][0] <= t && t < points[k + 1][0]) {
      i = k;
      break;
    }
  }
  const [x0, y0] = points[i];
  const [x1, y1] = points[i + 1];
  const span = Math.max(1e-9, x1 - x0);
  return y0 + ((t - x0) / span) * (y1 - y0);
}

function schedule(points, steps) {
  const out = [];
  const denom = Math.max(1, steps - 1);
  for (let i = 0; i < steps; i += 1) {
    out.push(evalCurve(points, steps > 1 ? i / denom : 0));
  }
  return out;
}

function parseAxis(text, int) {
  const out = [];
  for (const chunk of String(text ?? "").split(/[,;\s]+/)) {
    if (!chunk) continue;
    const value = Number(chunk);
    if (!Number.isFinite(value)) continue;
    out.push(int ? Math.round(value) : value);
  }
  return out;
}

function formatNumber(value, int) {
  if (int) return String(Math.round(value));
  return String(Number(Number(value).toFixed(3)));
}

function formatAxis(values, int) {
  return values.map((v) => formatNumber(v, int)).join(", ");
}

// ---------------------------------------------------------------------------

function buildPanel(node) {
  const widgets = {};
  for (const name of [
    "perturb_values",
    "substeps_values",
    "substeps_curve",
    "perturb_curve",
    "steps",
  ]) {
    const widget = node.widgets?.find((w) => w.name === name);
    if (!widget) return; // node shape changed — leave the stock widgets alone
    widgets[name] = widget;
  }
  if (typeof node.addDOMWidget !== "function") return; // old frontend: keep strings

  injectCSS();

  const values = {};
  for (const axis of AXES) {
    values[axis.widget] = parseAxis(widgets[axis.widget].value, axis.int);
    if (!values[axis.widget].length) values[axis.widget] = [axis.min];
  }
  const curves = {};
  for (const curve of CURVES) {
    curves[curve.widget] = parseCurve(widgets[curve.widget].value);
  }

  const container = document.createElement("div");
  container.className = "as-panel";

  // --- header -------------------------------------------------------------
  const head = document.createElement("div");
  head.className = "as-head";
  const summary = document.createElement("span");
  summary.className = "as-summary";
  const cellSelect = document.createElement("select");
  cellSelect.title = "Which grid cell the plots are drawn in";
  const presetSelect = document.createElement("select");
  const saveButton = document.createElement("button");
  saveButton.textContent = "Save";
  saveButton.title = "Save these axes as a named sweep";
  head.append(summary, cellSelect, presetSelect, saveButton);

  // --- axis chips ---------------------------------------------------------
  const chipRows = {};
  const axisBodies = [];
  for (const axis of AXES) {
    const body = document.createElement("div");
    body.className = "as-axis";
    const title = document.createElement("div");
    title.className = "as-axis-title";
    const chips = document.createElement("div");
    chips.className = "as-chips";
    body.append(title, chips);
    axisBodies.push(body);
    chipRows[axis.widget] = { axis, title, chips };
  }

  // --- curve plots --------------------------------------------------------
  const plots = {};
  const plotBodies = [];
  for (const curve of CURVES) {
    const body = document.createElement("div");
    body.className = "as-plot";
    const plotHead = document.createElement("div");
    plotHead.className = "as-plot-head";
    const title = document.createElement("span");
    title.className = "as-plot-title";
    const removeButton = document.createElement("button");
    removeButton.textContent = "−";
    removeButton.title = "Remove the selected point";
    removeButton.disabled = true;
    const presetRow = document.createElement("div");
    presetRow.className = "as-presets";

    const canvas = document.createElement("canvas");
    const canvasBox = document.createElement("div");
    canvasBox.className = "as-canvas-box";
    canvasBox.appendChild(canvas);
    plotHead.append(title, removeButton);
    body.append(plotHead, canvasBox, presetRow);
    plotBodies.push(body);

    const state = {
      curve,
      canvas,
      canvasBox,
      title,
      removeButton,
      points: curves[curve.widget],
      selected: -1,
      scale: 1,
      steps: 12,
    };
    plots[curve.widget] = state;

    for (const [name, points] of Object.entries(curve.presets)) {
      const button = document.createElement("button");
      button.textContent = name;
      button.addEventListener("click", () => {
        state.points = points.map(([x, y]) => [x, y]);
        state.selected = -1;
        commitCurve(state);
        renderAll();
      });
      presetRow.appendChild(button);
    }

    removeButton.addEventListener("click", () => {
      if (state.selected < 1 || state.selected > state.points.length - 2) return;
      state.points.splice(state.selected, 1);
      state.selected = -1;
      commitCurve(state);
      renderAll();
    });

    attachPointerHandlers(state);
  }

  container.append(head, ...axisBodies, ...plotBodies);

  // --- state helpers ------------------------------------------------------
  function gridCells() {
    const cells = [];
    for (const y of values.substeps_values) {
      for (const x of values.perturb_values) cells.push([x, y]);
    }
    return cells;
  }

  function previewCell() {
    const cells = gridCells();
    const index = Number(cellSelect.value);
    return cells[Number.isFinite(index) && cells[index] ? index : 0] ?? [0, 0];
  }

  function commitCurve(state) {
    widgets[state.curve.widget].value = formatCurve(state.points);
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true);
  }

  function commit(axis) {
    let next = values[axis.widget].map((v) =>
      axis.int ? Math.round(v) : Number(v.toFixed(3))
    );
    next = next.map((v) => clamp(v, axis.min, axis.max));
    values[axis.widget] = next.length ? next : [axis.min];
    widgets[axis.widget].value = formatAxis(values[axis.widget], axis.int);
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true);
  }

  function presets() {
    node.properties = node.properties ?? {};
    node.properties.sweepPresets = node.properties.sweepPresets ?? {};
    return node.properties.sweepPresets;
  }

  function refreshPresetOptions() {
    const saved = presets();
    const keep = presetSelect.value;
    presetSelect.replaceChildren();
    const current = document.createElement("option");
    current.value = "";
    current.textContent = "— current —";
    presetSelect.appendChild(current);
    for (const name of Object.keys(saved).sort()) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      presetSelect.appendChild(option);
    }
    presetSelect.value = saved[keep] ? keep : "";
  }

  function refreshCellOptions(cells) {
    const keep = cellSelect.value;
    cellSelect.replaceChildren();
    cells.forEach(([x, y], index) => {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = `p=${formatNumber(x, false)} sub=${formatNumber(y, true)}`;
      cellSelect.appendChild(option);
    });
    cellSelect.value = cells[Number(keep)] ? keep : String(cells.length - 1);
  }

  // --- rendering ----------------------------------------------------------
  function renderAxis(axis) {
    const row = chipRows[axis.widget];
    row.title.textContent = `${axis.label} · ${formatNumber(axis.min, axis.int)}–${formatNumber(axis.max, axis.int)}`;
    row.chips.replaceChildren();

    values[axis.widget].forEach((value, index) => {
      const chip = document.createElement("div");
      chip.className = "as-chip";
      const input = document.createElement("input");
      input.type = "number";
      input.step = String(axis.step);
      input.min = String(axis.min);
      input.max = String(axis.max);
      input.value = formatNumber(value, axis.int);

      input.addEventListener("change", () => {
        const parsed = Number(input.value);
        if (!Number.isFinite(parsed)) {
          chip.classList.add("as-invalid");
          return;
        }
        chip.classList.remove("as-invalid");
        values[axis.widget][index] = parsed;
        commit(axis);
        input.value = formatNumber(values[axis.widget][index], axis.int);
        renderAll();
      });

      const remove = document.createElement("button");
      remove.textContent = "×";
      remove.title = "Remove this value";
      remove.addEventListener("click", () => {
        if (values[axis.widget].length <= 1) return;
        values[axis.widget].splice(index, 1);
        commit(axis);
        renderAll();
      });

      chip.append(input, remove);
      row.chips.appendChild(chip);
    });

    const add = document.createElement("button");
    add.className = "as-add";
    add.textContent = "+";
    add.title = "Add a value";
    add.addEventListener("click", () => {
      const list = values[axis.widget];
      const last = list[list.length - 1] ?? axis.min;
      let next = round3(last + axis.step);
      if (next > axis.max) next = axis.min;
      while (list.includes(next) && next + axis.step <= axis.max) {
        next = round3(next + axis.step);
      }
      if (list.includes(next)) return;
      list.push(next);
      commit(axis);
      renderAll();
    });
    row.chips.appendChild(add);
  }

  function renderAll() {
    for (const axis of AXES) renderAxis(axis);

    const cells = gridCells();
    summary.textContent = `${values.perturb_values.length} × ${values.substeps_values.length} = ${cells.length} tiles`;
    summary.classList.toggle("as-bad", cells.length > MAX_TILES);
    summary.title =
      cells.length > MAX_TILES
        ? `Over the ${MAX_TILES}-tile cap; the node will refuse to run.`
        : "Each tile is a full render at the same seed.";

    refreshCellOptions(cells);
    const [perturb, substeps] = previewCell();

    for (const curve of CURVES) {
      const state = plots[curve.widget];
      state.steps = Math.max(1, Math.round(Number(widgets.steps.value) || 20));
      state.scale = curve.kind === "substeps" ? Math.max(1, substeps) : Math.max(1, perturb);
      drawPlot(state);
      updateRemoveButton(state);
    }
  }

  // --- canvas -------------------------------------------------------------
  function drawPlot(state) {
    const { canvas, points } = state;
    const rect = state.canvasBox.getBoundingClientRect();
    const width = Math.max(60, rect.width);
    const height = Math.max(40, rect.height);
    const dpr = window.devicePixelRatio || 1;
    const pw = Math.round(width * dpr);
    const ph = Math.round(height * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const left = 30;
    const right = 6;
    const top = 6;
    const bottom = 13;
    const plotW = Math.max(10, width - left - right);
    const plotH = Math.max(10, height - top - bottom);

    const px = (t) => left + t * plotW;
    const py = (norm) => top + (1 - norm) * plotH;

    // grid
    ctx.strokeStyle = GRID;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i += 1) {
      const x = px(i / 4);
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + plotH);
      ctx.stroke();
    }
    for (let i = 0; i <= 2; i += 1) {
      const y = py(i / 2);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(left + plotW, y);
      ctx.stroke();
    }

    const perStep = schedule(points, state.steps);
    const isSubsteps = state.curve.kind === "substeps";

    // Per-step values for the previewed cell, so the curve reads in real units.
    if (isSubsteps) {
      const barW = plotW / state.steps;
      ctx.fillStyle = ACCENT_SOFT;
      perStep.forEach((ratio, index) => {
        const count = Math.round(ratio * state.scale);
        if (count <= 0) return;
        const norm = clamp(count / state.scale, 0, 1);
        ctx.fillRect(
          px(index / state.steps) + 0.5,
          py(norm),
          Math.max(1, barW - 1),
          top + plotH - py(norm)
        );
      });
    }

    // The 1.0 line means "exact paper resample" once the scale exceeds it.
    if (!isSubsteps && state.scale > 1) {
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(232,161,92,0.45)";
      ctx.beginPath();
      const y = py(1 / state.scale);
      ctx.moveTo(left, y);
      ctx.lineTo(left + plotW, y);
      ctx.stroke();
      ctx.restore();
    }

    // curve
    ctx.strokeStyle = ACCENT;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    const denom = Math.max(1, state.steps - 1);
    for (let i = 0; i < state.steps; i += 1) {
      const t = state.steps > 1 ? i / denom : 0;
      const x = px(t);
      const y = py(clamp(evalCurve(points, t), 0, 1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // control points
    points.forEach(([x, y], index) => {
      const cx = px(clamp(x, 0, 1));
      const cy = py(clamp(y, 0, 1));
      ctx.beginPath();
      ctx.arc(cx, cy, index === state.selected ? 5.5 : 4, 0, Math.PI * 2);
      ctx.fillStyle = index === state.selected ? ACCENT : "#1b1b21";
      ctx.fill();
      ctx.strokeStyle = ACCENT;
      ctx.lineWidth = 1.4;
      ctx.stroke();
    });

    // labels
    ctx.fillStyle = DIM;
    ctx.font = "9px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    const topUnit = isSubsteps
      ? `${Math.round(state.scale)}`
      : formatNumber(state.scale, false);
    ctx.fillText(topUnit, left - 3, top + 4);
    ctx.fillText("0", left - 3, top + plotH);
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText("0", left, height - 1);
    ctx.textAlign = "right";
    ctx.fillText(String(state.steps - 1), left + plotW, height - 1);

    state.title.textContent = isSubsteps
      ? `${state.curve.title} · max ${Math.round(state.scale)}× per step`
      : `${state.curve.title} · max ${formatNumber(state.scale, false)}`;
  }

  function plotGeometry(state) {
    const rect = state.canvasBox.getBoundingClientRect();
    const left = 30;
    const right = 6;
    const top = 6;
    const plotW = Math.max(10, rect.width - left - right);
    const plotH = Math.max(10, rect.height - top - 13);
    return { left, right, top, plotW, plotH, rect };
  }

  function attachPointerHandlers(state) {
    const { canvas } = state;
    let dragging = -1;

    const toData = (event) => {
      const { left, top, plotW, plotH, rect } = plotGeometry(state);
      const x = clamp((event.clientX - rect.left - left) / plotW, 0, 1);
      const y = clamp(1 - (event.clientY - rect.top - top) / plotH, 0, 1);
      return { x, y };
    };

    const pick = (event) => {
      const { left, top, plotW, plotH, rect } = plotGeometry(state);
      let best = -1;
      let bestDist = 14 * 14;
      state.points.forEach(([x, y], index) => {
        const cx = rect.left + left + clamp(x, 0, 1) * plotW;
        const cy = rect.top + top + (1 - clamp(y, 0, 1)) * plotH;
        const dist = (event.clientX - cx) ** 2 + (event.clientY - cy) ** 2;
        if (dist < bestDist) {
          bestDist = dist;
          best = index;
        }
      });
      return best;
    };

    canvas.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      event.stopPropagation();
      canvas.setPointerCapture?.(event.pointerId);
      const hit = pick(event);
      if (hit >= 0) {
        dragging = hit;
        state.selected = hit;
      } else {
        // Tap empty space to add a control point there.
        const { x, y } = toData(event);
        state.points.push([round3(x), round3(y)]);
        state.points.sort((a, b) => a[0] - b[0]);
        dragging = state.points.findIndex((p) => Math.abs(p[0] - round3(x)) < 1e-6);
        state.selected = dragging;
        commitCurve(state);
      }
      drawPlot(state);
      updateRemoveButton(state);
    });

    canvas.addEventListener("pointermove", (event) => {
      if (dragging < 0) return;
      event.preventDefault();
      const { x, y } = toData(event);
      const points = state.points;
      const isFirst = dragging === 0;
      const isLast = dragging === points.length - 1;
      // Ends stay pinned to the domain so the curve keeps its span.
      points[dragging] = [isFirst ? 0 : isLast ? 1 : x, round3(y)];
      commitCurve(state);
      drawPlot(state);
    });

    const endDrag = (event) => {
      if (dragging < 0) return;
      dragging = -1;
      canvas.releasePointerCapture?.(event.pointerId);
      commitCurve(state);
      drawPlot(state);
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
  }

  function updateRemoveButton(state) {
    const removable = state.selected > 0 && state.selected < state.points.length - 1;
    state.removeButton.disabled = !removable;
  }

  // --- events -------------------------------------------------------------
  cellSelect.addEventListener("change", renderAll);

  presetSelect.addEventListener("change", () => {
    const saved = presets()[presetSelect.value];
    if (!saved) return;
    for (const axis of AXES) {
      const loaded = saved[axis.widget];
      if (!Array.isArray(loaded) || !loaded.length) continue;
      values[axis.widget] = loaded.map(Number).filter(Number.isFinite);
      commit(axis);
    }
    renderAll();
  });

  saveButton.addEventListener("click", () => {
    const name = window.prompt("Save this sweep as:", "");
    const trimmed = name?.trim();
    if (!trimmed) return;
    const snap = {};
    for (const axis of AXES) snap[axis.widget] = [...values[axis.widget]];
    presets()[trimmed] = snap;
    refreshPresetOptions();
    presetSelect.value = trimmed;
  });

  // `steps` changes the X domain of both plots.
  const stepsWidget = widgets.steps;
  const stepsCallback = stepsWidget.callback;
  stepsWidget.callback = function () {
    const result = stepsCallback?.apply(this, arguments);
    renderAll();
    return result;
  };

  renderAll();

  const domWidget = node.addDOMWidget("sweep_panel", "sweep_panel", container, {
    serialize: false,
    hideOnZoom: false,
    getValue: () => "",
    setValue: () => {},
  });

  // Fill whatever height the node has left after its own widgets, clamped hard
  // at both ends. The ceiling is what stops a resize feedback loop.
  domWidget.computeSize = (width) => {
    let used = 0;
    for (const widget of node.widgets ?? []) {
      if (widget === domWidget) continue;
      const size = typeof widget.computeSize === "function" ? widget.computeSize(width) : null;
      if (Array.isArray(size)) used += Math.max(0, size[1]);
    }
    const chrome = (globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30) + 20;
    return [width, clamp(node.size[1] - used - chrome, MIN_PANEL_H, MAX_PANEL_H)];
  };

  // One coalesced redraw per frame: a resize can fire many times in a row, and
  // each redraw resizes the canvas backing store.
  let pendingFrame = 0;
  function scheduleRedraw() {
    if (pendingFrame) return;
    pendingFrame = requestAnimationFrame(() => {
      pendingFrame = 0;
      for (const curve of CURVES) drawPlot(plots[curve.widget]);
    });
  }

  const onResize = node.onResize;
  node.onResize = function () {
    const result = onResize?.apply(this, arguments);
    scheduleRedraw();
    return result;
  };

  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(scheduleRedraw);
    observer.observe(container);
    node.__asObserver = observer;
  }

  // The strings stay the API contract, so the stock widgets are hidden rather
  // than removed — removing them would shift widgets_values on every workflow.
  for (const name of ["perturb_values", "substeps_values", "substeps_curve", "perturb_curve"]) {
    widgets[name].type = "hidden";
    widgets[name].computeSize = () => [0, -4];
  }

  node.__asRefresh = () => {
    for (const axis of AXES) {
      values[axis.widget] = parseAxis(widgets[axis.widget].value, axis.int);
      if (!values[axis.widget].length) values[axis.widget] = [axis.min];
    }
    for (const curve of CURVES) {
      plots[curve.widget].points = parseCurve(widgets[curve.widget].value);
      plots[curve.widget].selected = -1;
    }
    renderAll();
    refreshPresetOptions();
  };

  // Keep the remove button honest as the selection changes.
  node.__asOnConfigure = () => {
    refreshPresetOptions();
    for (const curve of CURVES) updateRemoveButton(plots[curve.widget]);
  };
}

if (!globalThis.__animalensSweepPanel) {
  globalThis.__animalensSweepPanel = true;

  app.registerExtension({
    name: "AnimaLens.SweepPanel",
    async beforeRegisterNodeDef(nodeType, nodeData) {
      if (nodeData.name !== NODE_NAME) return;

      const onNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const result = onNodeCreated?.apply(this, arguments);
        try {
          buildPanel(this);
        } catch (error) {
          // A broken panel must never cost the user the node itself.
          console.warn("[animalens-sweep] panel failed to build", error);
        }
        return result;
      };

      const onConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const result = onConfigure?.apply(this, arguments);
        this.__asRefresh?.();
        this.__asOnConfigure?.();
        return result;
      };

      const onRemoved = nodeType.prototype.onRemoved;
      nodeType.prototype.onRemoved = function () {
        this.__asObserver?.disconnect();
        return onRemoved?.apply(this, arguments);
      };
    },
  });
}
