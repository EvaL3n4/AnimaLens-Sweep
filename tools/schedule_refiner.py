"""Whittle a 4-step sigma schedule by tournament, keeping the history on disk.

Why this exists
---------------
At 4 steps a literal sigma list is three numbers: ``(σ1, σ2, σ3)`` with
``σ0 = 1`` and ``σ4 = 0`` fixed. For ``euler`` the list is the *entire* schedule
- each step is ``x + (σᵢ₊₁ − σᵢ)·d(x, σᵢ)`` - so "find good sigmas" is a local
search in a small continuous space, not a hunt through arbitrary lists.

The cost is evaluation, not search. This tool does the bookkeeping so a round
costs one sheet and a handful of looks instead of a spreadsheet:

  plan     -> prints the ``schedule_values`` string for the next round
  record   -> stores which tile won (and optionally the best-scoring tile)
  show     -> the history so far

Round 1 is a two-parameter analytic family, not random triples: interior sigmas
are ``warp(t, shift) ** gamma``, which contains the plain shift sweep at
``gamma = 1`` and bends it in a direction shift cannot reach. Later rounds are
single-axis perturbations around the incumbent, with the incumbent re-rendered
as a control so you never drift toward "grittier" without noticing.

Everything here is stdlib. It never imports torch or comfy, so it runs on a
laptop while the renders happen on Modal.

Usage
-----
    python schedule_refiner.py init --model moss-refined-realism-V4 \\
        --lora moss_base_4step_chk27000 --prompt egirl_night
    python schedule_refiner.py plan
    # ... paste the printed axis into the node's schedule_values, render ...
    python schedule_refiner.py record --winner 4 --best-scored 7 --note "best skin"
    python schedule_refiner.py plan
"""

import argparse
import json
import os
import sys

# sgm_uniform at 4 steps, in normalized time. The family is defined on these so
# that gamma = 1, shift = s reproduces exactly what the scheduler would give.
BASE_T = (0.75, 0.5, 0.25)

ROUND1_SHIFTS = (1.5, 2.0, 3.0)
ROUND1_GAMMAS = (0.75, 1.0, 1.5)

NUDGE_FACTORS = (0.9, 1.1)

# Candidates per round. Nine is one 3x3 sheet: more is a longer read than the
# information is worth, and a round is meant to cost a handful of looks.
MAX_CANDIDATES = 9

# Below this max-abs interior distance two candidates are the same experiment.
NEAR_DUPLICATE = 0.02

DEFAULT_STATE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "trials",
    "schedule_sweeps.json",
)


# ---------------------------------------------------------------------------
# Family
# ---------------------------------------------------------------------------


def warp(t, shift):
    """ComfyUI's time-SNR shift, verbatim (comfy/model_sampling.py)."""
    return shift * t / (1 + (shift - 1) * t)


def family_interior(shift, gamma, base_t=BASE_T):
    """Interior sigmas for one (shift, gamma) pair.

    ``gamma`` = 1 is the plain shift sweep. Since every ``warp`` value is below 1
    except at t = 1, a gamma above 1 lowers the interior (later steps take bigger
    strides) and a gamma below 1 raises it. That is the bend shift cannot make.
    """
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    return [warp(t, shift) ** gamma for t in base_t]


def as_sigmas(interior):
    """Wrap an interior triple in the fixed endpoints."""
    return [1.0] + [round(value, 3) for value in interior] + [0.0]


def validate(interior):
    """Reject an interior that would not be a valid schedule."""
    if not interior:
        return False
    previous = 1.0
    for value in interior:
        if not 0.0 < value < previous:
            return False
        previous = value
    return True


def same_experiment(a, b, tolerance=NEAR_DUPLICATE):
    if len(a) != len(b):
        return False
    return max(abs(x - y) for x, y in zip(a, b)) < tolerance


def dedupe(candidates):
    """Drop candidates that repeat one already kept, preserving order."""
    kept = []
    for label, interior in candidates:
        if not validate(interior):
            continue
        if any(same_experiment(interior, other) for _, other in kept):
            continue
        kept.append((label, interior))
    return kept


def plan_family():
    """Round 1: the (shift, gamma) grid, minus its own near-duplicates."""
    candidates = []
    for shift in ROUND1_SHIFTS:
        for gamma in ROUND1_GAMMAS:
            label = f"s={shift:g} γ={gamma:g}"
            candidates.append((label, family_interior(shift, gamma)))
    return dedupe(candidates)[:MAX_CANDIDATES]


# ---------------------------------------------------------------------------
# Local search
# ---------------------------------------------------------------------------


def axis_nudges(interior, factors=NUDGE_FACTORS):
    """One candidate per axis per factor - the directions that stay local."""
    out = []
    for axis in range(len(interior)):
        for factor in factors:
            candidate = list(interior)
            candidate[axis] = candidate[axis] * factor
            out.append((f"σ{axis + 1}×{factor:g}", candidate))
    return out


def global_nudges(interior, factors=NUDGE_FACTORS):
    """Every interior sigma moved together - the coarse move for a plateau."""
    return [
        (f"all×{factor:g}", [value * factor for value in interior])
        for factor in factors
    ]


def plan_refine(incumbent, secondary=None, stalled=False):
    """Round 2+: control + local perturbations around the best-known interiors.

    The incumbent is repeated first, as tile 1, because a sheet with no control
    cannot tell "better" from "grittier". ``secondary`` (the highest-scoring tile
    when that was not the winner) contributes its own perturbations, so the
    objective and the eye both steer.
    """
    incumbent = [round(value, 3) for value in incumbent]
    seeds = [("control", incumbent)]
    if secondary is not None:
        secondary = [round(value, 3) for value in secondary]
        if not same_experiment(secondary, incumbent):
            seeds.append(("scored", secondary))

    candidates = [("control", incumbent)]
    if stalled:
        # A plateau means the local axes are exhausted, so the coarse moves earn
        # the tiles ahead of another round of ±10%.
        candidates.extend(global_nudges(incumbent))
    candidates.extend(axis_nudges(incumbent))

    # The secondary (highest-scoring tile when it was not the winner) is a
    # tiebreaker, so its perturbations take whatever slots are left.
    if len(seeds) > 1:
        secondary_interior = seeds[1][1]
        candidates.append(("scored", secondary_interior))
        candidates.extend(
            (f"{label} · scored", candidate)
            for label, candidate in axis_nudges(secondary_interior)
        )

    return dedupe(candidates)[:MAX_CANDIDATES]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def load(path):
    if not os.path.exists(path):
        raise SystemExit(f"no state at {path} — run 'init' first")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save(path, state):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
        handle.write("\n")


def recorded_rounds(state):
    return [entry for entry in state["rounds"] if entry.get("winner") is not None]


def open_round(state):
    """The planned-but-unrecorded round, if any."""
    for entry in reversed(state["rounds"]):
        if entry.get("winner") is None:
            return entry
    return None


def winner_interior(entry):
    return entry["candidates"][entry["winner"] - 1]["interior"]


def stalled(state):
    """True when the last round's control tile beat every perturbation.

    That means the axis nudges are exhausted and the next round should spend its
    tiles on the coarse global moves instead.
    """
    rounds = recorded_rounds(state)
    return bool(rounds) and rounds[-1]["winner"] == 1


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def render_axis(candidates):
    return " | ".join(
        ", ".join(f"{value:g}" for value in as_sigmas(item["interior"]))
        for item in candidates
    )


def describe_round(state):
    entry = open_round(state)
    planned = entry["candidates"]
    print(f"round {entry['round']}: {len(planned)} candidates")
    for position, item in enumerate(planned, start=1):
        sigmas = as_sigmas(item["interior"])
        body = ", ".join(f"{value:.3f}" for value in sigmas)
        print(f"  #{position}  {body}   ({item['label']})")
    print()
    print("schedule_values:")
    print(render_axis(planned))
    print()
    print("shift_values: 1   (a literal list ignores shift; the node requires one)")


def planned_candidates(state):
    """Candidates for the round being planned, computing them on first call."""
    rounds = state["rounds"]
    if rounds and rounds[-1].get("winner") is None:
        return rounds[-1]["candidates"]

    if not rounds:
        candidates = plan_family()
    else:
        last = rounds[-1]
        incumbent = winner_interior(last)
        secondary = None
        if last.get("best_scored") and last["best_scored"] != last["winner"]:
            secondary = last["candidates"][last["best_scored"] - 1]["interior"]
        candidates = plan_refine(incumbent, secondary, stalled=stalled(state))

    entry = {
        "round": len(rounds) + 1,
        "candidates": [
            {"label": label, "interior": [round(v, 3) for v in interior]}
            for label, interior in candidates
        ],
        "winner": None,
        "best_scored": None,
        "note": "",
    }
    state["rounds"].append(entry)
    return entry["candidates"]


def cmd_init(args):
    state = load_or_empty(args.state)
    state.update({"model": args.model, "lora": args.lora, "prompt": args.prompt})
    save(args.state, state)
    print(f"tracking {args.state}")


def load_or_empty(path):
    if os.path.exists(path):
        return load(path)
    return {"model": "", "lora": "", "prompt": "", "rounds": []}


def cmd_plan(args):
    state = load_or_empty(args.state)
    planned_candidates(state)
    save(args.state, state)
    describe_round(state)


def cmd_record(args):
    state = load_or_empty(args.state)
    entry = open_round(state)
    if entry is None:
        raise SystemExit("no round is waiting for a verdict — run 'plan' first")
    total = len(entry["candidates"])
    for name in ("winner", "best_scored"):
        value = getattr(args, name)
        if value is not None and not 1 <= value <= total:
            raise SystemExit(f"--{name.replace('_', '-')} {value} is outside 1-{total}")
    entry["winner"] = args.winner
    entry["best_scored"] = args.best_scored
    entry["note"] = args.note or ""
    save(args.state, state)

    chosen = entry["candidates"][args.winner - 1]
    print(f"round {entry['round']} winner: #{args.winner} ({chosen['label']})")
    print("  " + ", ".join(f"{v:.3f}" for v in as_sigmas(chosen["interior"])))
    if stalled(state):
        print("  the control won — next round will try the coarse global moves")


def cmd_show(args):
    state = load_or_empty(args.state)
    if not state["rounds"]:
        print("no rounds yet")
        return
    print(
        f"{state.get('model', '?')} + {state.get('lora', '?')}  [{state.get('prompt', '')}]"
    )
    for entry in state["rounds"]:
        winner = entry.get("winner")
        best = entry.get("best_scored")
        status = "pending" if winner is None else f"winner #{winner}"
        print(f"\nround {entry['round']}  ({status})")
        for position, item in enumerate(entry["candidates"], start=1):
            marks = []
            if position == winner:
                marks.append("winner")
            if position == best:
                marks.append("best-scored")
            tag = f"  [{', '.join(marks)}]" if marks else ""
            body = ", ".join(f"{v:.3f}" for v in as_sigmas(item["interior"]))
            print(f"  #{position}  {body}   {item['label']}{tag}")
        if entry.get("note"):
            print(f"  note: {entry['note']}")


def cmd_best(args):
    state = load_or_empty(args.state)
    rounds = recorded_rounds(state)
    if not rounds:
        print("nothing recorded yet", file=sys.stderr)
        raise SystemExit(1)
    chosen = winner_interior(rounds[-1])
    print(", ".join(f"{value:g}" for value in as_sigmas(chosen)))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--state", default=DEFAULT_STATE)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser(
        "init", help="name the model / LoRA / prompt this log belongs to"
    )
    init.add_argument("--model", default="")
    init.add_argument("--lora", default="")
    init.add_argument("--prompt", default="")
    init.set_defaults(func=cmd_init)

    plan = sub.add_parser("plan", help="print the next round's schedule_values")
    plan.set_defaults(func=cmd_plan)

    record = sub.add_parser("record", help="store the verdict for the open round")
    record.add_argument("--winner", type=int, required=True)
    record.add_argument("--best-scored", type=int, default=None)
    record.add_argument("--note", default="")
    record.set_defaults(func=cmd_record)

    show = sub.add_parser("show", help="print the history")
    show.set_defaults(func=cmd_show)

    best = sub.add_parser("best", help="print the current winner's sigmas")
    best.set_defaults(func=cmd_best)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
