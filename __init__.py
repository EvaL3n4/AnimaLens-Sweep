"""animalens-sweep — parameter sweeps for ComfyUI samplers.

Two nodes, one pack: ``sweep.py`` sweeps the Self-Refining Sampler+'s knobs,
``schedule_sweep.py`` sweeps a flow model's shift and sigma schedule. This file
makes both importable under ComfyUI's loader and bakes the web panel's
cache-busting loader.

``web/sweep_panel.js`` is generated from ``web/sweep_panel.js.template`` at
custom-node load time, with the impl's content hash substituted in. The panel
itself lives in ``web/js/`` so ComfyUI only auto-loads the stub.
"""

import hashlib
import logging
import os
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from schedule_sweep import (  # noqa: E402
    NODE_CLASS_MAPPINGS as SCHEDULE_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as SCHEDULE_NODE_DISPLAY_NAME_MAPPINGS,
)
from sweep import (  # noqa: E402
    NODE_CLASS_MAPPINGS as SWEEP_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as SWEEP_NODE_DISPLAY_NAME_MAPPINGS,
)

NODE_CLASS_MAPPINGS = {**SWEEP_NODE_CLASS_MAPPINGS, **SCHEDULE_NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {
    **SWEEP_NODE_DISPLAY_NAME_MAPPINGS,
    **SCHEDULE_NODE_DISPLAY_NAME_MAPPINGS,
}

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]


def _bake_impl_version() -> None:
    """Generate sweep_panel.js from its template with a content-hash version."""
    web_dir = Path(__file__).parent / "web"
    impl_path = web_dir / "js" / "sweep_panel_impl.js"
    template_path = web_dir / "sweep_panel.js.template"
    out_path = web_dir / "sweep_panel.js"

    try:
        impl_bytes = impl_path.read_bytes()
        template_text = template_path.read_text()
    except OSError as exc:
        logging.warning("[animalens-sweep] cache-bust bake failed: %s", exc)
        return

    impl_version = hashlib.sha256(impl_bytes).hexdigest()[:12]
    new_text = template_text.replace("__ANIMALENS_SWEEP_IMPL_VERSION__", impl_version)

    try:
        existing = out_path.read_text()
    except OSError:
        existing = None

    if existing != new_text:
        out_path.write_text(new_text)
        logging.info(
            "[animalens-sweep] baked sweep_panel.js with impl version %s", impl_version
        )


_bake_impl_version()
