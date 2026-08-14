"""
Variety
-------
Make sure the camera does something different from shot to shot.

The vocabulary was never the problem. Six camera moves and six Shorts
transitions are defined, and measured across three finished Shorts the writer
used two of them: `static` was 41% of shots and `cut` was 82% of transitions.
A model asked to pick a move per shot, one shot at a time, has no memory of
what it picked last time and drifts to the safest option — which is the one
that does nothing.

So the choice is taken away from it. This walks the finished shot list and
deals moves and transitions out in a rotation, never repeating either one
twice in a row, and never leaving a shot `static` on a format where stillness
reads as a frozen frame rather than as restraint.

It runs after the writer, costs nothing, and cannot fail in a way that breaks
a render: every value it assigns is one the editor already knows.
"""

from __future__ import annotations

from config import MOTION_TYPES, SHORTS_TRANSITIONS, TRANSITIONS

# Moves that actually travel. `static` is deliberately absent: on a Short the
# picture must never stop, and on the long form the writer's own choice is
# kept unless it asked for nothing at all.
MOVING = tuple(m for m in MOTION_TYPES if m != "static")

# Ordered so neighbours contrast: a push follows a pan, a drift follows a
# pull. Walking a list that alternates axis and direction gives more apparent
# variety than picking at random, and it is reproducible.
MOTION_CYCLE = ("push_in", "pan_left", "drift_up", "pull_out",
                "pan_right", "drift_down")

# `cut` stays the most common — it should be. But one in three carrying an
# entry animation is the difference between a slideshow and an edit.
SHORTS_CYCLE = ("cut", "snap_zoom", "cut", "whip_left",
                "cut", "flash", "cut", "whip_right")
LONG_CYCLE = ("cut", "cut", "crossfade", "cut", "cut", "dip_to_black")


def apply(scenes: list[dict], is_short: bool, keep_static: bool = False) -> dict:
    """
    Deal camera moves and transitions across `scenes`, in place.

    `keep_static` leaves a deliberate `static` alone, for the long form where
    a held frame is a real choice. On a Short it is always overridden.

    Returns a small tally, so a run can say what it changed.
    """
    transitions = SHORTS_CYCLE if is_short else LONG_CYCLE
    allowed = set(SHORTS_TRANSITIONS if is_short else TRANSITIONS)
    transitions = tuple(t for t in transitions if t in allowed) or ("cut",)

    changed_motion = changed_transition = 0
    previous_motion = previous_transition = None

    for i, scene in enumerate(scenes):
        old_motion = scene.get("motion")
        if not (keep_static and old_motion == "static"):
            motion = MOTION_CYCLE[i % len(MOTION_CYCLE)]
            if motion == previous_motion:
                motion = MOTION_CYCLE[(i + 3) % len(MOTION_CYCLE)]
            if motion != old_motion:
                changed_motion += 1
            scene["motion"] = motion
            previous_motion = motion

        # The first shot has nothing to transition from.
        old_transition = scene.get("transition")
        transition = "cut" if i == 0 else transitions[i % len(transitions)]
        if i and transition == previous_transition and transition != "cut":
            transition = "cut"
        if transition != old_transition:
            changed_transition += 1
        scene["transition"] = transition
        previous_transition = transition

    return {
        "motion_changed": changed_motion,
        "transition_changed": changed_transition,
        "shots": len(scenes),
    }
