# ruff: noqa: E501  (prompt lines are kept whole so the model reads them unwrapped)
"""Prompt templates for agent episodes, shared by every harness.

Rendered into the opening message (brief/task.md) and brief/robot.md; edit the strings here to change what
the model reads. `prefix` is the robot tool-name prefix the harness shows the model.
"""

import json

ROBOT = """\
# Robot `{robot}`

- Poses are in `{reference_frame}`: {base_axes}. Camera optical frames: {camera_axes}.
- Joint angles: {angle_unit}. Control period: {step_dt} s.

## Action columns

Indices are zero-based. The end of each range is exclusive.

{parts}

## End effectors

Each arm's `eef_pose` and every end-effector goal place its tool frame; goal positions are the tool origin, not the fingertips.
Use one arm at a time when both arms would reach into the same confined space. Keep the other arm clear.

{tools}

## Cameras

{cameras}
"""

ROBOT_PART = "- `{name}` ({kind}): columns {start}–{stop}, fields {fields}, limits {limits}"

ROBOT_TOOL = (
    "- `{name}`: the fingers point along tool {approach}, with the fingertips {reach} m from the tool origin; "
    "they close along tool {closing}.{down}"
)

ROBOT_CAMERA = "- `{name}`: {width}×{height}, mounted on {mount}, intrinsics {intrinsics}"


def robot(card):
    """The robot description card from the start packet, as text."""

    def limits(part):
        # A gripper column is a closure in [0, 1]; the card's gripper limits are the joint stroke.
        if part["kind"] == "gripper":
            return "[0, 1]"
        if not part["joint_limits"]:
            return "none"
        return json.dumps([[round(low, 4), round(high, 4)] for low, high in part["joint_limits"]])

    parts = (
        ROBOT_PART.format(
            name=part["name"],
            kind=part["kind"],
            start=part["slice"][0],
            stop=part["slice"][1],
            fields=", ".join(part["fields"]),
            limits=limits(part),
        )
        + (f". {part['description']}" if part.get("description") else "")
        for part in card["action_layout"]
    )
    tools = (
        ROBOT_TOOL.format(
            name=part["name"],
            approach=part["tool"]["approach_axis"],
            reach=part["tool"]["fingertip_m"],
            closing=part["tool"]["closing_axis"],
            down=f" Fingers straight down (reachable): quaternion_wxyz {json.dumps(part['tool']['fingers_down_wxyz'])}."
            if part["tool"]["fingers_down_wxyz"]
            else "",
        )
        for part in card["action_layout"]
        if "tool" in part
    )
    cameras = (
        ROBOT_CAMERA.format(
            name=camera["name"],
            width=camera["resolution"][0],
            height=camera["resolution"][1],
            mount=camera["mount"] or "the base",
            intrinsics=json.dumps([[round(value, 2) for value in row] for row in camera["intrinsics"]]),
        )
        for camera in card["cameras"]
    )
    return ROBOT.format(
        robot=card["robot"],
        reference_frame=card["reference_frame"],
        base_axes=card["axes"]["robot_base"],
        camera_axes=card["axes"]["camera"],
        angle_unit=card["units"]["angle"],
        step_dt=round(card["step_dt"], 4),
        parts="\n".join(parts),
        tools="\n".join(tools),
        cameras="\n".join(cameras),
    )
