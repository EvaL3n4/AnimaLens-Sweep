// animalens-sweep — version-busting loader stub.
//
// This file is a STABLE, NEVER-EDIT-DIRECTLY shim. Its only job is to import
// js/sweep_panel_impl.js with a query-string version derived from the impl's
// content hash.
//
// The IMPL_VERSION literal below is rewritten by animalens-sweep/__init__.py
// at custom-node load time using sha256(js/sweep_panel_impl.js)[:12].
//
// The impl lives in ./js/ on purpose: ComfyUI auto-loads only the .js files at
// the top of WEB_DIRECTORY, so a subdirectory keeps the impl from being
// imported a second time as its own extension.

const IMPL_VERSION = "eb57a9a2ca45";
await import(`./js/sweep_panel_impl.js?v=${IMPL_VERSION}`);
