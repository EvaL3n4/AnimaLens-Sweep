// animalens-sweep — visual axis editor for "Self-Refine+ Parameter Sweep".
//
// The node's two axes are plain comma-separated STRING widgets so they survive
// workflow JSON, the API prompt format, and a headless dispatch to Modal. This
// panel is only an editor for them: every edit writes back into the widget, so
// the strings stay the single source of truth and nothing here runs at prompt
// time.
//
// Loaded via sweep_panel.js (the version-busting stub) from ./js/ so ComfyUI
// does not also import this file as its own extension.

import { app } from "../../../scripts/app.js";

const NODE_NAME = "AnimaLensSelfRefineSweep";
const MAX_TILES = 64;

// Row layout, in CSS pixels. computeSize is derived from these, so the node
// grows and shrinks with one number rather than drifting out of sync.
const HEAD_H = 30;
const ROW_H = 74;
const PREVIEW_H = 122;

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

const CSS = `
.as-panel {
  display: flex; flex-direction: column; gap: 8px;
  padding: 8px; box-sizing: border-box;
  font: 11px/1.35 system-ui, sans-serif; color: #d7d7de;
  background: #17171b; border-radius: 6px;
}
.as-head { display: flex; align-items: center; gap: 6px; }
.as-summary { flex: 1; font-weight: 600; color: #e8e8ef; }
.as-summary.as-bad { color: #ff8f8f; }
.as-panel select {
  background: #232329; color: #d7d7de; border: 1px solid #33333c;
  border-radius: 4px; font: inherit; padding: 1px 3px; max-width: 92px;
}
.as-panel button {
  background: #26262e; color: #d7d7de; border: 1px solid #3a3a45;
  border-radius: 4px; font: inherit; padding: 1px 6px; cursor: pointer;
}
.as-panel button:hover { background: #32323c; }
.as-axis { display: flex; flex-direction: column; gap: 4px; }
.as-axis-title { color: #9a9aa8; text-transform: uppercase; letter-spacing: .04em; font-size: 9px; }
.as-chips { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.as-chip {
  display: flex; align-items: center; gap: 2px;
  background: #23232b; border: 1px solid #363642; border-radius: 5px; padding: 1px 2px;
}
.as-chip.as-invalid { border-color: #b45454; }
.as-chip input {
  width: 46px; background: transparent; border: 0; color: #e8e8ef;
  font: inherit; text-align: center; outline: none;
  -moz-appearance: textfield;
}
.as-chip input::-webkit-outer-spin-button,
.as-chip input::-webkit-inner-spin-button { -webkit-appearance: none; margin: 0; }
.as-chip button { border: 0; background: transparent; color: #78788a; padding: 0 3px; }
.as-chip button:hover { color: #ff9a9a; background: transparent; }
.as-add {
  border: 1px dashed #3f3f4c !important; color: #8f8f9e !important;
  border-radius: 5px; padding: 1px 8px !important;
}
.as-preview-label { color: #9a9aa8; text-transform: uppercase; letter-spacing: .04em; font-size: 9px; }
.as-grid {
  display: grid; gap: 2px; overflow: auto;
  max-height: ${PREVIEW_H - 26}px; align-content: start;
}
.as-cell {
  background: #22222a; border: 1px solid #2e2e38; border-radius: 3px;
  padding: 2px 3px; font-size: 9px; color: #a8a8ba;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
`;

function injectCSS() {
  if (document.getElementById("as-panel-css")) return;
  const style = document.createElement("style");
  style.id = "as-panel-css";
  style.textContent = CSS;
  document.head.appendChild(style);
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
  return String(Number(value.toFixed(3)));
}

function formatAxis(values, int) {
  return values.map((v) => formatNumber(v, int)).join(", ");
}

function buildPanel(node) {
  const widgets = {};
  for (const axis of AXES) {
    const widget = node.widgets?.find((w) => w.name === axis.widget);
    if (!widget) return; // node shape changed — leave the stock widgets alone
    widgets[axis.widget] = widget;
  }
  if (typeof node.addDOMWidget !== "function") return; // old frontend: keep strings

  injectCSS();

  const values = {};
  for (const axis of AXES) {
    values[axis.widget] = parseAxis(widgets[axis.widget].value, axis.int);
    if (!values[axis.widget].length) values[axis.widget] = [axis.min];
  }

  const container = document.createElement("div");
  container.className = "as-panel";

  // Header: tile count + saved sweep definitions.
  const head = document.createElement("div");
  head.className = "as-head";
  const summary = document.createElement("span");
  summary.className = "as-summary";
  const presetSelect = document.createElement("select");
  const saveButton = document.createElement("button");
  saveButton.textContent = "Save";
  saveButton.title = "Save these axes as a named sweep";
  const deleteButton = document.createElement("button");
  deleteButton.textContent = "×";
  deleteButton.title = "Delete the selected saved sweep";
  head.append(summary, presetSelect, saveButton, deleteButton);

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

  const previewLabel = document.createElement("div");
  previewLabel.className = "as-preview-label";
  previewLabel.textContent = "Grid (columns = X)";
  const grid = document.createElement("div");
  grid.className = "as-grid";

  container.append(head, ...axisBodies, previewLabel, grid);

  function presets() {
    node.properties = node.properties ?? {};
    node.properties.sweepPresets = node.properties.sweepPresets ?? {};
    return node.properties.sweepPresets;
  }

  function snapshot() {
    const snap = {};
    for (const axis of AXES) snap[axis.widget] = [...values[axis.widget]];
    return snap;
  }

  function commit(axis) {
    let next = values[axis.widget].map((v) =>
      axis.int ? Math.round(v) : Number(v.toFixed(3))
    );
    next = next.map((v) => Math.min(axis.max, Math.max(axis.min, v)));
    values[axis.widget] = next.length ? next : [axis.min];
    widgets[axis.widget].value = formatAxis(values[axis.widget], axis.int);
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true);
  }

  function refreshPresetOptions() {
    const saved = presets();
    presetSelect.innerHTML = "";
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
  }

  function renderGrid() {
    const xs = values.perturb_values;
    const ys = values.substeps_values;
    const total = xs.length * ys.length;

    summary.textContent = `${xs.length} × ${ys.length} = ${total} tiles`;
    summary.classList.toggle("as-bad", total > MAX_TILES);
    summary.title =
      total > MAX_TILES
        ? `Over the ${MAX_TILES}-tile cap; the node will refuse to run.`
        : "Each tile is a full render at the same seed.";

    grid.style.gridTemplateColumns = `repeat(${xs.length}, minmax(0, 1fr))`;
    grid.replaceChildren();
    // Rows are Y (substeps), columns are X (perturb) — the same layout the
    // contact sheet uses, so the preview matches what comes back.
    for (const y of ys) {
      for (const x of xs) {
        const cell = document.createElement("div");
        cell.className = "as-cell";
        cell.textContent = `p=${formatNumber(x, false)} sub=${formatNumber(y, true)}`;
        grid.appendChild(cell);
      }
    }
  }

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
        renderGrid();
      });

      const remove = document.createElement("button");
      remove.textContent = "×";
      remove.title = "Remove this value";
      remove.addEventListener("click", () => {
        if (values[axis.widget].length <= 1) return;
        values[axis.widget].splice(index, 1);
        commit(axis);
        renderAxis(axis);
        renderGrid();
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
      let next = last + axis.step;
      if (next > axis.max) next = axis.min;
      // Nudge past a duplicate so "+" always produces a new column.
      while (list.includes(next) && next + axis.step <= axis.max) next += axis.step;
      if (list.includes(next)) return;
      list.push(next);
      commit(axis);
      renderAxis(axis);
      renderGrid();
    });
    row.chips.appendChild(add);
  }

  function renderAll() {
    for (const axis of AXES) renderAxis(axis);
    renderGrid();
  }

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
    presets()[trimmed] = snapshot();
    refreshPresetOptions();
    presetSelect.value = trimmed;
  });

  deleteButton.addEventListener("click", () => {
    const name = presetSelect.value;
    if (!name) return;
    delete presets()[name];
    refreshPresetOptions();
  });

  renderAll();
  refreshPresetOptions();

  const domWidget = node.addDOMWidget("sweep_panel", "sweep_panel", container, {
    serialize: false,
    hideOnZoom: false,
    getValue: () => "",
    setValue: () => {},
  });
  domWidget.computeSize = (width) => [
    width,
    HEAD_H + AXES.length * ROW_H + PREVIEW_H,
  ];

  // LiteGraph does not always grow a node for a newly added DOM widget, and a
  // squashed panel is worse than a slightly oversized node.
  const needed = HEAD_H + AXES.length * ROW_H + PREVIEW_H + 44;
  try {
    if (node.size[1] < needed) node.setSize([Math.max(node.size[0], 320), needed]);
  } catch {
    /* sizing is cosmetic; never fail the node over it */
  }

  // The strings stay the API contract, so the stock widgets are hidden rather
  // than removed — removing them would shift widgets_values on every workflow.
  for (const axis of AXES) {
    widgets[axis.widget].type = "hidden";
    widgets[axis.widget].computeSize = () => [0, -4];
  }

  // Re-sync after a workflow load overwrites the widget values.
  node.__asRefresh = () => {
    for (const axis of AXES) {
      values[axis.widget] = parseAxis(widgets[axis.widget].value, axis.int);
      if (!values[axis.widget].length) values[axis.widget] = [axis.min];
    }
    renderAll();
    refreshPresetOptions();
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
        return result;
      };
    },
  });
}
