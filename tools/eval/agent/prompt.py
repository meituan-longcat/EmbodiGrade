# ruff: noqa: E501  (prompt text read by the model preserves its original line breaks)
"""Opening evaluation messages and prompts for the provider and tool image probes."""

TASK = """\
{task}

You operate the robot through the robot tools in your tool list; brief/robot.md describes the robot.
- Robot tool names start with `{prefix}`.
- Budget: {budget} accepted move calls.{move_details} Other tools are not counted.
- Unused moves earn nothing. Complete all requested actions and leave the scene in the requested final state. When something fails, falls or seems out of reach, try another way (the other arm, another grasp, sliding it back within reach) instead of giving up.
- Keep working until the move budget is used up. Stop earlier only by calling `done`: when the task is complete, or when you have listed every remaining part, however small, and each one is impossible.
{reference}"""

CONNECT_PROMPT = (
    "Look at the attached image. State the color of the square on the left and the shape on the right. "
    "Reply with only those two words."
)
TOOL_IMAGE_PROMPT = (
    "Call get_observation with one camera in cameras, then use your own tools to open the saved camera "
    "file and vision-probe.jpg. Describe at least three visible objects in the camera image, then "
    "describe the two shapes in vision-probe.jpg. Call done without moving the robot."
)


def task(start, prefix, reference):
    """The opening message from the episode metadata."""
    return TASK.format(
        task=start["task"],
        prefix=prefix,
        budget=start["max_inference_steps"],
        move_details=(
            " Pass joint-target rows to move."
            if start.get("robot_tools") == "minimal"
            else " A move with multiple arm goals counts as one call."
        ),
        reference=f"- Reference image: {reference}.\n" if reference else "",
    )
