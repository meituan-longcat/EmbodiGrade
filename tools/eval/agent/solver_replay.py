"""Apply the solver's recorded native commands through the robot MCP service."""

import json

from mcp import types

from sim import Command, CommandType
from sim.utils.tools import InvalidToolCall, RobotTools, array, obj
from tools.agent.harness.replay import COMMAND_TOOL


class SolverReplay(RobotTools):
    """Expose the command timeline and normal episode completion to the mock agent."""

    def allowed_tools(self):
        return COMMAND_TOOL, "done"

    def specs(self):
        row = obj(
            {
                "step": {"type": "integer"},
                "command.type": {"type": "string", "enum": [self.command.value]},
                "command.values": array({"type": "number"}, len(self.hold), len(self.hold)),
            },
            ["step", "command.type", "command.values"],
        )
        return [
            types.Tool(
                name=COMMAND_TOOL,
                description="Apply recorded joint targets and native gripper openings, one per control step.",
                inputSchema=obj({"commands": array(row, 1)}, ["commands"]),
            ),
            types.Tool(
                name="done", description="Finish the recording and settle the episode.", inputSchema=obj({})
            ),
        ]

    def request(self, name, arguments):
        if name == "done":
            return super().request(name, arguments)
        try:
            commands = _decode_commands(arguments["commands"], self.env.task, self.env.physics.frame)
        except (KeyError, TypeError, ValueError) as error:
            raise InvalidToolCall(str(error)) from error
        self.admit()
        self.timed("execution_s", self.execute_commands, commands)
        return dict(ok=True, result={})

    def execute_commands(self, commands):
        for command in commands:
            self.obs, _, _ = self.advance(self.obs, command, 0)
            self.hold = command.values.copy()
            self.hold[self.grip_columns] = 1 - self.hold[self.grip_columns]


def read_commands(path, task):
    """Load a solver timeline starting at reset."""
    with path.open() as stream:
        return _decode_commands((json.loads(line) for line in stream), task, 0)


def _decode_commands(rows, task, frame):
    command_type = CommandType.MOBILE_QPOS if task.robot.mobile_control else CommandType.QPOS
    commands = []
    for step, row in enumerate(rows, frame + 1):
        if row.keys() != {"step", "command.type", "command.values"} or row["step"] != step:
            raise ValueError(f"Step {step}: expected sequential robot command rows")
        command = Command(row["command.type"], row["command.values"])
        if command.type != command_type:
            raise ValueError(f"Step {step}: expected {command_type}, received {command.type}")
        command.validate_width(task.robot)
        commands.append(command)
    if 0 < task.max_sim_steps < frame + len(commands):
        raise ValueError("The trajectory exceeds the scene's control-frame budget.")
    return commands
