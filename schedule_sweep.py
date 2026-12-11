"""Shift / sigma-schedule sweep node for flow-matching DiTs.

``sweep.py`` sweeps the *sampler's* knobs. This one sweeps the *schedule's*:
a flow model's ``shift`` (the ``ModelSamplingDiscreteFlow`` time-SNR warp) and
the scheduler that turns that sigma curve into a finite step list. For a 4-step
distilled LoRA those two choices decide almost everything, because a 4-step run
only ever sees four sigmas — shift 1 and shift 5 on MOSS-Image do not share a
single midpoint:

    shift 1, simple:   1.0000, 0.6670, 0.3340, 0.0010, 0
    shift 5, simple:   1.0000, 0.9097, 0.7173, 0.0244, 0

The comparison is only honest if the noise is held constant, so the node draws
one noise tensor and reuses it for every cell. The shift patch is not
reimplemented here either: it looks ``ModelSamplingSD3`` up in ComfyUI's node
registry and calls its ``patch``, so the sigma warp stays defined in exactly one
place upstream.

Axis X is ``shift_values``, axis Y is ``schedule_values`` — each Y entry is
either a scheduler name or a literal comma-separated sigma list (which replaces
the computed schedule outright, and therefore needs a single shift).
"""

import importlib
import json
import math
import os
import re
import sys

import torch

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils

from sweep import (
    MAX_TILES,
    build_sheet,
    decode_latent,
    parse_values,
    representative_cells,
)

SHIFT_NODE_ID = "ModelSamplingSD3"

# Mirrors the node's own widget bound (io.Float.Input max=100.0). A pasted value
# would sail past it because execute()/patch() calls bypass schema validation.
SHIFT_MAX = 100.0

# Shift 0 maps every timestep to sigma 0 (``a*t / (1 + (a-1)*t)`` with a=0), so
# the sampler would denoise nothing. Bound it away from the degenerate case
# instead of spending a tile to find out.
SHIFT_MIN = 0.001

DEFAULT_SHIFT_VALUES = "1, 1.5, 2, 3, 5"
DEFAULT_SCHEDULE_VALUES = "simple, sgm_uniform"

# A pasted line break is a plausible way to separate two schedules; so is "|".
_SCHEDULE_SPLIT = re.compile(r"[|\n]")


def sampling_node_class():
    """Return the registered ``ModelSamplingSD3`` node class.

    Imported lazily: at load time this module is imported *by* ``__init__``, so
    a module-level ``import nodes`` would be circular.
    """
    import nodes

    node_cls = nodes.NODE_CLASS_MAPPINGS.get(SHIFT_NODE_ID)
    if node_cls is None:
        raise RuntimeError(
            f"'{SHIFT_NODE_ID}' is not registered with ComfyUI. It ships with "
            "ComfyUI core (comfy_extras/nodes_model_advanced.py); a registry "
            "without it means the checkout is broken, not that a custom node "
            "is missing."
        )
    return node_cls


def validate_sigmas(values, where):
    """Reject a literal sigma list that would silently ruin the comparison."""
    if len(values) < 2:
        raise ValueError(
            f"schedule_values: '{where}' is a sigma list of {len(values)} value(s); "
            "a schedule needs at least two (start and 0)."
        )
    if any(value < 0.0 for value in values):
        raise ValueError(f"schedule_values: '{where}' contains a negative sigma.")
    for before, after in zip(values, values[1:]):
        if after > before:
            raise ValueError(
                f"schedule_values: '{where}' is not non-increasing "
                f"({before:g} -> {after:g}). Sampling walks the list in order."
            )
    if values[-1] != 0.0:
        raise ValueError(
            f"schedule_values: '{where}' must end in 0 so the tile fully "
            f"denoises; it ends in {values[-1]:g}."
        )


def parse_schedules(raw):
    """Parse axis Y into ``[("scheduler", name) | ("sigmas", [float, ...])]``.

    Entries are separated by ``|`` or a line break. An entry that names a
    scheduler is a scheduler; anything else is parsed as a comma-separated sigma
    list. Naming a *sampler* here is the likely paste mistake, so it gets its own
    message rather than "not a valid number".
    """
    text = "" if raw is None else str(raw)
    entries = [entry.strip() for entry in _SCHEDULE_SPLIT.split(text)]
    entries = [entry for entry in entries if entry]
    if not entries:
        raise ValueError(
            "schedule_values is empty — give at least one scheduler name or sigma list."
        )

    schedulers = {name.lower(): name for name in comfy.samplers.KSampler.SCHEDULERS}
    samplers = {name.lower() for name in comfy.samplers.KSampler.SAMPLERS}

    schedules = []
    for entry in entries:
        key = entry.lower()
        if key in schedulers:
            schedules.append(("scheduler", schedulers[key]))
            continue
        if key in samplers:
            raise ValueError(
                f"schedule_values: '{entry}' is a sampler, not a scheduler. The "
                "base sampler is its own widget; axis Y takes schedulers "
                f"({', '.join(sorted(schedulers.values()))}) or sigma lists."
            )
        # "simple, karras" is a natural paste, and it cannot be confused with a
        # sigma list because sigma lists are numbers. Only take it as several
        # schedulers when every chunk names one.
        chunks = [chunk.strip() for chunk in entry.split(",")]
        if len(chunks) > 1 and all(chunk.lower() in schedulers for chunk in chunks):
            schedules.extend(
                ("scheduler", schedulers[chunk.lower()]) for chunk in chunks
            )
            continue
        try:
            values = parse_values(entry, float, "schedule_values")
        except ValueError:
            raise ValueError(
                f"schedule_values: '{entry}' is neither a scheduler "
                f"({', '.join(sorted(schedulers.values()))}) nor a "
                "comma-separated sigma list."
            ) from None
        validate_sigmas(values, entry)
        schedules.append(("sigmas", values))
    return schedules


def apply_shift(model, shift):
    """Return a clone of ``model`` whose flow shift is ``shift``.

    ``multiplier`` is read from the model's existing sampling object rather than
    hard-coded: MOSS-Image and the other flow DiTs use 1000, but the patch should
    preserve whatever convention the checkpoint was loaded with.
    """
    current = model.get_model_object("model_sampling")
    multiplier = int(getattr(current, "multiplier", 1000))
    patched = sampling_node_class()().patch(
        model, shift=float(shift), multiplier=multiplier
    )
    return patched[0]


def schedule_label(shift, kind, value, index):
    """Short per-tile caption, prefixed with the tile number.

    The prefix is what makes a tournament possible: "winner 4" has to mean one
    tile. A literal list is spelled out by its interior sigmas, because with
    several lists in one grid a label like ``σ4`` identifies nothing.
    """
    if kind == "scheduler":
        return f"#{index + 1} s={shift:g} {value}"
    shown = "/".join(f"{v:.2f}" for v in value[1:-1][:3])
    if len(value) - 2 > 3:
        shown += "…"
    return f"#{index + 1} {shown}"


# ---------------------------------------------------------------------------
# Optional look scoring
# ---------------------------------------------------------------------------
#
# ``lora-eval/candid_evaluator.py`` already measures the failure modes a bad
# schedule produces - blown highlights, crushed shadows, grain that is either
# absent or fried, waxy-versus-over-sharpened skin, saturation clipping - and
# prices them against hand-picked bands. Scoring the grid with it means judging
# the top four tiles instead of all of them.
#
# It is *not* a substitute for the eye: the rubric is "looks like a candid phone
# photograph", so a studio-gloss prompt scores badly by design. That is why the
# score is advisory and the sheet keeps grid order.
#
# The module only exists inside the Modal image (/opt/lora-eval, baked by
# app.py). A bare ComfyUI install has no such directory, so the import degrades
# to "no scores" rather than failing the render.

EVAL_PATH_ENV = "ANIMALENS_LORA_EVAL"
EVAL_PATH_DEFAULT = "/opt/lora-eval"

_EVALUATOR = []
_WARNED = []


def look_score_module():
    """Return the candid evaluator module, or None if this install has none."""
    if _EVALUATOR:
        return _EVALUATOR[0]

    module = None
    try:
        module = importlib.import_module("candid_evaluator")
    except ImportError:
        path = os.environ.get(EVAL_PATH_ENV, EVAL_PATH_DEFAULT)
        if os.path.isdir(path):
            if path not in sys.path:
                sys.path.append(path)
            try:
                module = importlib.import_module("candid_evaluator")
            except ImportError:
                module = None

    _EVALUATOR.append(module)
    return module


def score_image(module, image):
    """Score one decoded frame. Returns ``(score_or_None, metrics)``.

    ``_score_metrics`` is underscore-private, so its absence (an older or edited
    copy in the image) degrades to "metrics but no score" instead of raising.
    """
    array = image.detach().to(device="cpu", dtype=torch.float32).numpy()
    metrics = module.measure(array)
    scorer = getattr(module, "_score_metrics", None)
    if scorer is None:
        return None, metrics
    try:
        score = scorer(metrics, module.DEFAULTS, None)[0]
    except (KeyError, TypeError, ValueError):
        return None, metrics
    return float(score), metrics


class AnimaLensScheduleSweep:
    """Render a grid of flow-shift / scheduler combinations under one fixed seed."""

    CATEGORY = "AnimaLens/sampling"
    FUNCTION = "sweep"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("images", "sheet", "manifest")
    OUTPUT_TOOLTIPS = (
        "Every swept render, row-major (one image per grid cell).",
        "Labeled contact sheet of the same renders — a single file, which is "
        "what reads best in the mobile gallery.",
        "JSON array mapping each tile index to the shift, schedule and the "
        "sigma list that schedule actually produced.",
    )
    DESCRIPTION = (
        "Sweeps a flow model's shift and scheduler in one prompt: model and "
        "conditioning load once, the seed and noise stay fixed across tiles, and "
        "the whole grid comes back as a batch plus a labeled sheet. Axis X is "
        "shift, axis Y is scheduler or a literal sigma list. Built for 4-step "
        "distilled LoRAs, where four sigmas are the entire schedule."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "vae": ("VAE",),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        # Same reason as sweep.py: a seed that drifts between
                        # queues would break cross-run comparison.
                        "tooltip": "Held constant across the whole grid — this is "
                        "what makes the tiles comparable. No randomize control: "
                        "edit it by hand.",
                    },
                ),
                "steps": (
                    "INT",
                    {"default": 4, "min": 1, "max": 200, "step": 1},
                ),
                "cfg": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1},
                ),
                "denoise": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "base_sampler": (
                    comfy.samplers.KSampler.SAMPLERS,
                    {
                        "default": "euler",
                        "tooltip": "The sampler every tile uses. It is held "
                        "constant on purpose — this node sweeps the schedule, "
                        "not the integrator.",
                    },
                ),
                "shift_values": (
                    "STRING",
                    {
                        "default": DEFAULT_SHIFT_VALUES,
                        "multiline": False,
                        "tooltip": "Axis X: flow shifts (0-100). 1 leaves the "
                        "sigma curve linear in timestep; higher values spend more "
                        "of the run at high noise. The loader default for "
                        "MOSS-Image is 1.0, its own example uses 5 at 50 steps.",
                    },
                ),
                "schedule_values": (
                    "STRING",
                    {
                        "default": DEFAULT_SCHEDULE_VALUES,
                        "multiline": False,
                        "tooltip": "Axis Y, separated by '|' or a line break. "
                        "Each entry is a scheduler name (simple, sgm_uniform, …) "
                        "or a literal descending sigma list ending in 0, e.g. "
                        "'1, 0.667, 0.334, 0'. A literal list ignores the shift "
                        "axis, so give a single shift when you use one.",
                    },
                ),
            },
            "optional": {
                "score_tiles": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Score each tile with lora-eval's candid-photo "
                        "metrics (blown highlights, grain, waxy skin, …) and print "
                        "the score into its label and the manifest. Advisory only — "
                        "the rubric is 'looks like a phone photo', so it misjudges a "
                        "studio-gloss prompt. Silently skipped where lora-eval is "
                        "not installed.",
                    },
                ),
                "tile_columns": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_TILES,
                        "step": 1,
                        "tooltip": "Sheet columns. 0 = one column per X value.",
                    },
                ),
                "label_tiles": ("BOOLEAN", {"default": True}),
                "label_font_size": (
                    "INT",
                    {"default": 22, "min": 8, "max": 96, "step": 1},
                ),
                "verbose": ("BOOLEAN", {"default": False}),
            },
        }

    def sweep(
        self,
        model,
        positive,
        negative,
        latent,
        vae,
        seed,
        steps,
        cfg,
        denoise,
        base_sampler,
        shift_values,
        schedule_values,
        score_tiles=True,
        tile_columns=0,
        label_tiles=True,
        label_font_size=22,
        verbose=False,
    ):
        shift_axis = parse_values(shift_values, float, "shift_values")
        for value in shift_axis:
            if not SHIFT_MIN <= value <= SHIFT_MAX:
                raise ValueError(
                    f"shift_values: {value:g} is outside "
                    f"{SHIFT_MIN:g}-{SHIFT_MAX:g}. Zero collapses every sigma to "
                    "zero, which samples nothing."
                )

        schedules = parse_schedules(schedule_values)
        if len(shift_axis) > 1 and any(kind == "sigmas" for kind, _ in schedules):
            raise ValueError(
                f"shift_values has {len(shift_axis)} values but "
                "schedule_values contains a literal sigma list. A literal list "
                "replaces the schedule outright, so every shift column would be "
                "identical. Give one shift, or name a scheduler instead."
            )
        if any(kind == "sigmas" for kind, _ in schedules) and float(denoise) != 1.0:
            raise ValueError(
                f"denoise is {denoise:g} but schedule_values contains a literal "
                "sigma list. Trimming a hand-written schedule is ambiguous, and "
                "KSampler is not involved, so denoise would silently do nothing. "
                "Write the shorter list instead."
            )

        # Y is the outer loop, matching expand_grid's row-major convention: one
        # sheet row per schedule, one column per shift.
        grid = [(shift, schedule) for schedule in schedules for shift in shift_axis]

        if len(grid) > MAX_TILES:
            raise ValueError(
                f"Grid is {len(grid)} tiles, over the {MAX_TILES} limit. "
                "Trim the axes rather than sweep 100 renders by accident."
            )

        samples = latent["samples"]
        if samples.shape[0] != 1:
            raise ValueError(
                f"latent batch size is {samples.shape[0]}; a sweep needs 1. "
                "Use a batch of 1 so every tile shares identical noise."
            )

        # One noise tensor for every tile: the only variables in the comparison
        # are shift and schedule.
        latent_image = comfy.sample.fix_empty_latent_channels(
            model,
            samples,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None),
        )
        noise_mask = latent.get("noise_mask", None)
        noise = comfy.sample.prepare_noise(latent_image, seed)
        base = comfy.samplers.sampler_object(base_sampler)

        progress = comfy.utils.ProgressBar(len(grid))
        tiles = []
        manifest = []

        for index, (shift, (kind, value)) in enumerate(grid):
            comfy.model_management.throw_exception_if_processing_interrupted()

            patched = apply_shift(model, shift)
            if kind == "scheduler":
                ksampler = comfy.samplers.KSampler(
                    patched,
                    steps=steps,
                    device=model.load_device,
                    sampler=base_sampler,
                    scheduler=value,
                    denoise=denoise,
                    model_options=patched.model_options,
                )
                sigmas = ksampler.sigmas
            else:
                sigmas = torch.tensor(value, dtype=torch.float32)

            if len(sigmas) < 2:
                raise ValueError(
                    f"Scheduler '{value}' produced {len(sigmas)} sigmas; need at "
                    "least 2. Check steps/denoise."
                )

            samples_out = comfy.sample.sample_custom(
                patched,
                noise,
                cfg,
                base,
                sigmas,
                positive,
                negative,
                latent_image,
                noise_mask=noise_mask,
                disable_pbar=not verbose,
                seed=seed,
            )
            # sample_custom returns the sampled tensor, not a LATENT dict. Rebuild
            # the dict as SamplerCustom does, dropping the input-only downscale
            # hints, so the VAE sees what a stock graph would hand it.
            decoded = latent.copy()
            decoded.pop("downscale_ratio_spacial", None)
            decoded.pop("downscale_ratio_temporal", None)
            decoded["samples"] = samples_out
            image = decode_latent(vae, decoded)
            # Park on CPU immediately so VRAM holds at most one decoded tile.
            tiles.append(image.to(device="cpu", dtype=torch.float32))

            label = schedule_label(shift, kind, value, index)
            manifest.append(
                {
                    "index": index,
                    "shift": shift,
                    "schedule": value if kind == "scheduler" else "literal",
                    "sigmas": [round(float(sigma), 6) for sigma in sigmas],
                    "label": label,
                }
            )
            progress.update(1)

            if verbose:
                print(f"[AnimaLens schedule sweep] {index + 1}/{len(grid)} {label}")

        batch = torch.cat(tiles, dim=0)
        del tiles

        cells, frames_per_cell = representative_cells(batch, len(grid))

        # Score after sampling, on the same first frame the sheet shows, so the
        # number and the tile describe the same pixels.
        if score_tiles:
            evaluator = look_score_module()
            if evaluator is None:
                if not _WARNED:
                    _WARNED.append(True)
                    print(
                        "[AnimaLens schedule sweep] score_tiles is on but "
                        "candid_evaluator is not importable (looked on sys.path "
                        f"and in {os.environ.get(EVAL_PATH_ENV, EVAL_PATH_DEFAULT)}); "
                        "tiles will be unlabeled by score."
                    )
            else:
                for cell, entry in zip(cells, manifest):
                    score, metrics = score_image(evaluator, cell)
                    entry["look_score"] = None if score is None else round(score, 4)
                    entry["metrics"] = {
                        key: round(float(value), 5) for key, value in metrics.items()
                    }
                ranked = sorted(
                    (item for item in manifest if item["look_score"] is not None),
                    key=lambda item: item["look_score"],
                    reverse=True,
                )
                for position, item in enumerate(ranked, start=1):
                    item["look_rank"] = position

        # A 2-D grid reads best one column per shift; a literal-list round has a
        # single shift, so fall back to the squarest layout instead of a strip.
        if int(tile_columns) > 0:
            columns = int(tile_columns)
        elif len(shift_axis) > 1:
            columns = len(shift_axis)
        else:
            columns = math.ceil(math.sqrt(len(grid)))

        labels = (
            [entry["label"] for entry in manifest] if label_tiles else [""] * len(grid)
        )
        for position, entry in enumerate(manifest):
            if entry.get("look_score") is not None:
                labels[position] = f"{labels[position]} · {entry['look_score']:.2f}"
        counts = {len(entry["sigmas"]) - 1 for entry in manifest}
        shown = (
            str(steps) if counts == {int(steps)} else "/".join(map(str, sorted(counts)))
        )
        title = f"{len(grid)} renders · seed {seed} · {shown} steps · cfg {cfg:g}"
        if frames_per_cell > 1:
            title += f" · frame 0 of {frames_per_cell}"
        sheet = build_sheet(
            cells,
            labels,
            columns=columns,
            font_size=int(label_font_size),
            title=title,
        )

        return (batch, sheet, json.dumps(manifest, indent=2))


NODE_CLASS_MAPPINGS = {"AnimaLensScheduleSweep": AnimaLensScheduleSweep}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimaLensScheduleSweep": "Shift / Sigma Sweep",
}
