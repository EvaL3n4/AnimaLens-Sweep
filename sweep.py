"""Parameter-sweep node for ComfyUI-SelfRefiningSamplerPlus.

``SamplerSelfRefinePlus`` emits a ``SAMPLER``, so one graph execution samples
once. A sweep therefore has to drive the sampling loop itself: this node takes
model + conditioning + latent, runs the pipeline once per grid cell, and returns
the whole grid.

The self-refining algorithm is deliberately *not* reimplemented here. The node
looks ``SamplerSelfRefinePlus`` up in ComfyUI's node registry and calls its
``execute`` classmethod once per cell, so curve semantics, uncertainty masking
and flow-matching detection stay in exactly one place upstream.

Two invariants make the comparison honest, and both are the entire point:

* the seed is fixed, so every cell is driven by the identical initial noise;
* the sigmas come from one ``KSampler`` constructed up front, so every cell
  denoises through the identical noise schedule.

Only the parameter pair changes between tiles.
"""

import json
import math
import os

import torch

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils

SELFREFINE_NODE_ID = "SamplerSelfRefinePlus"

# Mirrors SampleSelfRefinePlus's own defaults so a sweep with no curve edits
# matches the node as shipped.
DEFAULT_SUBSTEPS_CURVE = json.dumps(
    [
        [0.0, 0.0],
        [0.08, 0.0],
        [0.10, 1.0],
        [0.28, 1.0],
        [0.32, 0.34],
        [0.70, 0.34],
        [0.74, 0.0],
        [1.0, 0.0],
    ]
)

DEFAULT_PERTURB_CURVE = json.dumps([[0.0, 1.0], [1.0, 1.0]])

# A typo'd axis should not silently cost an hour of GPU time.
MAX_TILES = 64

# The upstream node declares these as widget bounds (io.Int.Input max=20,
# io.Float.Input max=3.0), but calling execute() directly bypasses schema
# validation — so a pasted value would sail past the bound and multiply the NFE
# count of every scheduled step. Enforced here instead.
SUBSTEPS_MAX = 20
PERTURB_MAX = 3.0

# Refined steps cost 1 + max_substeps NFEs rather than 1, so a large grid grows
# roughly linearly in wall-clock. 16 cells at the defaults is about 2x the NFE
# of a plain 20-step run.
DEFAULT_PERTURB_VALUES = "0, 0.5, 1.0, 1.5"
DEFAULT_SUBSTEPS_VALUES = "0, 1, 2, 4"


def selfrefine_node_class():
    """Return the registered ``SamplerSelfRefinePlus`` node class.

    Imported lazily: at load time this module is imported *by* ``nodes``, so a
    module-level ``import nodes`` would be circular.
    """
    import nodes

    node_cls = nodes.NODE_CLASS_MAPPINGS.get(SELFREFINE_NODE_ID)
    if node_cls is None:
        raise RuntimeError(
            f"'{SELFREFINE_NODE_ID}' is not registered with ComfyUI. "
            "ComfyUI-SelfRefiningSamplerPlus must be installed and pinned in "
            "custom_nodes.txt — this node sweeps its parameters and does not "
            "reimplement them."
        )
    return node_cls


def parse_values(raw, cast, axis_name):
    """Parse a comma-separated axis into a list of numbers.

    Tolerates spaces, semicolons and trailing commas — this is a text widget and
    people paste into it.
    """
    text = "" if raw is None else str(raw)
    chunks = [c.strip() for c in text.replace(";", ",").split(",")]
    values = []
    for chunk in chunks:
        if not chunk:
            continue
        try:
            values.append(cast(chunk))
        except ValueError:
            kind = "integer" if cast is int else "number"
            raise ValueError(f"{axis_name}: '{chunk}' is not a valid {kind}.") from None
    if not values:
        raise ValueError(f"{axis_name} is empty — give at least one value.")
    return values


def expand_grid(x_values, y_values):
    """Row-major grid: y is the row axis, x the column axis."""
    return [(x, y) for y in y_values for x in x_values]


def format_label(perturb, substeps):
    """Short per-tile caption. ``:g`` keeps 1.0 as '1' and 0.5 as '0.5'."""
    return f"p={perturb:g}  sub={substeps}"


def load_font(size):
    """Best available TrueType font at ``size``, falling back to Pillow's bitmap.

    matplotlib ships DejaVu and is present via Impact-Subpack's dependencies, so
    the fallback is mostly theoretical.
    """
    from PIL import ImageFont

    candidates = []
    try:
        import matplotlib

        candidates.append(
            os.path.join(
                os.path.dirname(matplotlib.__file__),
                "mpl-data",
                "fonts",
                "ttf",
                "DejaVuSans-Bold.ttf",
            )
        )
    except Exception:
        pass
    candidates.extend(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        ]
    )

    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tile_to_rgb_bytes(tile):
    """Pack an ``[H, W, C]`` float tile in [0, 1] into RGB bytes and its size.

    Deliberately avoids a numpy round-trip: the node then depends only on torch
    and Pillow, both of which are already on the image.
    """
    array = (tile.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().contiguous()
    if array.ndim == 2:
        array = array.unsqueeze(-1)

    channels = array.shape[-1]
    if channels == 1:
        array = array.repeat(1, 1, 3)
    elif channels == 2:
        array = array.repeat(1, 1, 2)[..., :3]
    elif channels > 3:
        array = array[..., :3]

    array = array.contiguous()
    buffer = bytearray(array.numel())
    torch.frombuffer(buffer, dtype=torch.uint8).copy_(array.flatten())
    return bytes(buffer), array.shape[0], array.shape[1]


def build_sheet(tiles, labels, columns=0, font_size=22, title=None):
    """Composite decoded tiles into one contact sheet, ``[1, H, W, 3]`` in [0, 1].

    ``tiles`` is a list of ``[H, W, C]`` float tensors. Labels are burned in
    below each tile so a single saved file is self-describing downstream — the
    mobile gallery only ever sees files, not node settings.
    """
    from PIL import Image, ImageDraw

    if not tiles:
        raise ValueError("nothing to composite")

    count = len(tiles)
    # Square-ish by default when a caller passes 0. The node itself passes an
    # explicit column count (one per X value); this is only a sane fallback.
    columns = int(columns) if columns else math.ceil(math.sqrt(count))
    columns = max(1, min(columns, count))
    rows = math.ceil(count / columns)
    height, width = tiles[0].shape[0], tiles[0].shape[1]

    font = load_font(font_size)
    pad = max(6, font_size // 2)
    bar = font_size + pad
    title_height = bar + pad if title else 0

    canvas = Image.new(
        "RGB",
        (columns * width, title_height + rows * (height + bar)),
        (12, 12, 14),
    )
    draw = ImageDraw.Draw(canvas)

    if title:
        draw.text((pad, pad // 2), title, font=font, fill=(235, 235, 240))

    for index, (tile, label) in enumerate(zip(tiles, labels)):
        row, col = divmod(index, columns)
        x0 = col * width
        y0 = title_height + row * (height + bar)

        raw, tile_h, tile_w = tile_to_rgb_bytes(tile)
        canvas.paste(Image.frombytes("RGB", (tile_w, tile_h), raw), (x0, y0))

        draw.rectangle(
            [x0, y0 + height, x0 + width, y0 + height + bar],
            fill=(24, 24, 28),
        )
        if label:
            draw.text(
                (x0 + pad, y0 + height + pad // 2),
                label,
                font=font,
                fill=(235, 235, 240),
            )

    raw = canvas.tobytes()
    sheet = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    sheet = sheet.reshape(canvas.height, canvas.width, 3)
    return sheet.float().div_(255.0).unsqueeze(0)


def decode_latent(vae, samples):
    """Decode a LATENT dict to an IMAGE tensor, matching ComfyUI's VAEDecode."""
    latent = samples["samples"]
    images = vae.decode(latent)
    if images.ndim == 5:
        # Combine the video batch/time axes, as VAEDecode does.
        images = images.reshape(
            -1, images.shape[-3], images.shape[-2], images.shape[-1]
        )
    return images


def representative_cells(batch, cell_count):
    """Pick one frame per grid cell out of a possibly-video batch.

    A video VAE decodes to ``[B*T, H, W, C]``, so each cell contributes several
    frames. Taking the first ``cell_count`` tiles instead would caption cell 0's
    later frames with cell 1's parameters.
    """
    if cell_count <= 0:
        raise ValueError("cell_count must be positive")
    frames_per_cell = max(1, batch.shape[0] // cell_count)
    return [batch[i * frames_per_cell] for i in range(cell_count)], frames_per_cell


class AnimaLensSelfRefineSweep:
    """Render a grid of Self-Refining Sampler+ settings under one fixed seed."""

    CATEGORY = "AnimaLens/sampling"
    FUNCTION = "sweep"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("images", "sheet", "manifest")
    OUTPUT_TOOLTIPS = (
        "Every swept render, row-major (one image per grid cell).",
        "Labeled contact sheet of the same renders — a single file, which is "
        "what reads best in the mobile gallery.",
        "JSON array mapping each tile index to the parameters that produced it.",
    )
    DESCRIPTION = (
        "Sweeps Self-Refining Sampler+ parameters in one prompt: model and "
        "conditioning load once, the seed and noise schedule stay fixed across "
        "tiles, and the whole grid comes back as a batch plus a labeled sheet. "
        "Axis X is perturb_strength_scale, axis Y is max_substeps."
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
                        # Deliberately no "control_after_generate": that adds a
                        # randomize/increment widget, and a seed that drifts
                        # between queues would break cross-run comparison.
                        "tooltip": "Held constant across the whole grid — this is "
                        "what makes the tiles comparable. No randomize control: "
                        "edit it by hand.",
                    },
                ),
                "steps": (
                    "INT",
                    {"default": 20, "min": 1, "max": 200, "step": 1},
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
                        "tooltip": "Base sampler for sigma_i -> sigma_{i+1}. Must "
                        "be a KSAMPLER — RES4LYFUnifiedSampler is not one.",
                    },
                ),
                "scheduler": (
                    comfy.samplers.KSampler.SCHEDULERS,
                    {"default": "simple"},
                ),
                "perturb_values": (
                    "STRING",
                    {
                        "default": DEFAULT_PERTURB_VALUES,
                        "multiline": False,
                        "tooltip": "Axis X: perturb_strength_scale values. 0 skips "
                        "refinement, 0-1 mixes noise, 1 is the paper, >1 boosts sigma.",
                    },
                ),
                "substeps_values": (
                    "STRING",
                    {
                        "default": DEFAULT_SUBSTEPS_VALUES,
                        "multiline": False,
                        "tooltip": "Axis Y: max_substeps values, 0-20. 0 leaves "
                        "that row completely unrefined as a baseline. Enforced "
                        "here because executing the sampler directly bypasses "
                        "its widget bounds.",
                    },
                ),
                "substeps_curve": (
                    "STRING",
                    {
                        "default": DEFAULT_SUBSTEPS_CURVE,
                        "multiline": False,
                        "tooltip": "JSON control points [[x, y], ...] where y in "
                        "[0, 1] is the ratio of max_substeps. Shared by all tiles.",
                    },
                ),
                "perturb_curve": (
                    "STRING",
                    {
                        "default": DEFAULT_PERTURB_CURVE,
                        "multiline": False,
                        "tooltip": "JSON control points [[x, y], ...] where y in "
                        "[0, 1] is scaled by each tile's perturb strength.",
                    },
                ),
                "uncertainty_metric": (
                    ["l1_mean", "l2_norm"],
                    {"default": "l1_mean"},
                ),
                "uncertainty_threshold": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                        "round": False,
                    },
                ),
                "certain_percentage": (
                    "FLOAT",
                    {
                        "default": 0.999,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.001,
                        "round": False,
                    },
                ),
            },
            "optional": {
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
        scheduler,
        perturb_values,
        substeps_values,
        substeps_curve,
        perturb_curve,
        uncertainty_metric,
        uncertainty_threshold,
        certain_percentage,
        tile_columns=0,
        label_tiles=True,
        label_font_size=22,
        verbose=False,
    ):
        perturb_axis = parse_values(perturb_values, float, "perturb_values")
        substeps_axis = parse_values(substeps_values, int, "substeps_values")

        for value in substeps_axis:
            if not 0 <= value <= SUBSTEPS_MAX:
                raise ValueError(
                    f"substeps_values: {value} is outside 0-{SUBSTEPS_MAX}, the "
                    "range the sampler node allows. Each substep is a full model "
                    "evaluation on every scheduled step of every tile."
                )
        for value in perturb_axis:
            if not 0.0 <= value <= PERTURB_MAX:
                raise ValueError(
                    f"perturb_values: {value:g} is outside 0-{PERTURB_MAX:g}, the "
                    "range the sampler node allows."
                )

        grid = expand_grid(perturb_axis, substeps_axis)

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

        # One schedule and one noise tensor for every tile: the only variables
        # in the comparison are the two swept parameters.
        ksampler = comfy.samplers.KSampler(
            model,
            steps=steps,
            device=model.load_device,
            sampler=base_sampler,
            scheduler=scheduler,
            denoise=denoise,
            model_options=model.model_options,
        )
        sigmas = ksampler.sigmas
        if len(sigmas) < 2:
            raise ValueError(
                f"Scheduler produced {len(sigmas)} sigmas; need at least 2. "
                "Check steps/denoise."
            )

        # Mirrors SamplerCustom: the empty latent is corrected to the model's
        # channel count before noise is drawn, otherwise models whose VAE does
        # not match the default empty latent (Anima's 16-channel Qwen VAE, for
        # one) get noise of the wrong shape.
        latent_image = comfy.sample.fix_empty_latent_channels(
            model,
            samples,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None),
        )
        noise_mask = latent.get("noise_mask", None)

        base = comfy.samplers.sampler_object(base_sampler)
        noise = comfy.sample.prepare_noise(latent_image, seed)
        node_cls = selfrefine_node_class()

        progress = comfy.utils.ProgressBar(len(grid))
        tiles = []

        for index, (perturb, substeps) in enumerate(grid):
            comfy.model_management.throw_exception_if_processing_interrupted()

            sampler = node_cls.execute(
                steps=steps,
                max_substeps=int(substeps),
                substeps_curve=substeps_curve,
                perturb_strength_scale=float(perturb),
                perturb_curve=perturb_curve,
                uncertainty_metric=uncertainty_metric,
                uncertainty_threshold=float(uncertainty_threshold),
                certain_percentage=float(certain_percentage),
                seed=int(seed),
                verbose=bool(verbose),
                sampler=base,
                latent=latent,
            )[0]

            samples_out = comfy.sample.sample_custom(
                model,
                noise,
                cfg,
                sampler,
                sigmas,
                positive,
                negative,
                latent_image,
                noise_mask=noise_mask,
                disable_pbar=not verbose,
                seed=seed,
            )
            # sample_custom returns the sampled tensor, not a LATENT dict. Rebuild
            # the dict exactly as SamplerCustom does, dropping the input-only
            # downscale hints, so the VAE sees what a stock graph would hand it.
            # Indexing the tensor as a dict raises "too many indices for tensor".
            decoded = latent.copy()
            decoded.pop("downscale_ratio_spacial", None)
            decoded.pop("downscale_ratio_temporal", None)
            decoded["samples"] = samples_out
            image = decode_latent(vae, decoded)
            # Park on CPU immediately so VRAM holds at most one decoded tile.
            # Host RAM stays float32 on purpose: `images` is a general IMAGE
            # output that may be chained into upscale/detail/inpaint nodes, so
            # quantising it to 8-bit to save RAM would be a silent lossy change.
            # MAX_TILES bounds the worst case instead.
            tiles.append(image.to(device="cpu", dtype=torch.float32))
            progress.update(1)

            if verbose:
                print(
                    f"[AnimaLens sweep] {index + 1}/{len(grid)} "
                    f"{format_label(perturb, substeps)}"
                )

        batch = torch.cat(tiles, dim=0)
        del tiles

        # A video VAE decodes to [B*T, H, W, C], so one cell contributes several
        # frames. Label one representative frame per cell rather than the first
        # N tiles, which would mis-caption video sweeps.
        cells, frames_per_cell = representative_cells(batch, len(grid))

        # One column per X value by default, so the grid reads as the axis
        # layout rather than an arbitrary strip.
        columns = int(tile_columns) if int(tile_columns) > 0 else len(perturb_axis)

        labels = (
            [format_label(p, s) for p, s in grid] if label_tiles else [""] * len(grid)
        )
        title = f"{len(grid)} renders · seed {seed} · {steps} steps · cfg {cfg:g}"
        if frames_per_cell > 1:
            title += f" · frame 0 of {frames_per_cell}"
        sheet = build_sheet(
            cells,
            labels,
            columns=columns,
            font_size=int(label_font_size),
            title=title,
        )

        manifest = json.dumps(
            [
                {
                    "index": index,
                    "perturb_strength_scale": perturb,
                    "max_substeps": substeps,
                    "label": format_label(perturb, substeps),
                }
                for index, (perturb, substeps) in enumerate(grid)
            ],
            indent=2,
        )

        return (batch, sheet, manifest)


NODE_CLASS_MAPPINGS = {"AnimaLensSelfRefineSweep": AnimaLensSelfRefineSweep}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimaLensSelfRefineSweep": "Self-Refine+ Parameter Sweep",
}
