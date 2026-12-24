"""Synchronous policy inference against the simulator's lockstep transport."""
import os
import time
from pathlib import Path

import numpy as np
import zmq

from eva_sim.core.control import WireAction, WireObservation
from eva_sim.policy.client import connect_policy
from eval.evaluation.runtime import append_trial


class PolicyBridge:
    def __init__(self, ports, endpoint, protocol, space, robot, timeout, horizon, check_alive):
        self.space = space
        self.timeout = timeout
        self.horizon = horizon
        self.check_alive = check_alive
        self.solver = None
        if space == "ee":
            from eva_sim.policy.pyroki import pyroki_arms

            is_arx = robot == "arx_x5_dual"
            arm_dir = "arx_x5" if is_arx else "i2rt_yam"
            path = Path(__file__).resolve().parents[2] / "assets/robots" / arm_dir / "arm.urdf"
            arm = dict(joints=[f"joint{i}" for i in range(1, 7)], eef_link="tcp")
            if is_arx:
                arm["reference_frame"] = "base_link"
            self.solver = pyroki_arms(path, [arm, arm], reg_weight=0.1,
                                      initial_qpos_groups=[[0., 1.58, .49, 1.15, 0., 0., 1.]] * 2)
        self.extra_state = {}
        for field in filter(None, os.environ.get("EVA_CLIENT_EXTRA_STATE", "").split(",")):
            name, start, end = field.split(":")
            self.extra_state[name] = slice(int(start), int(end))
        self.policy = connect_policy(protocol, *endpoint, space)
        ctx = zmq.Context.instance()
        self.obs = ctx.socket(zmq.SUB)
        self.obs.setsockopt(zmq.SUBSCRIBE, b"")
        self.obs.connect(f"tcp://127.0.0.1:{ports['obs']}")
        self.actions = ctx.socket(zmq.PUB)
        self.actions.connect(f"tcp://127.0.0.1:{ports['action']}")

    def close(self):
        self.obs.close(linger=0)
        self.actions.close(linger=0)
        self.policy.close()

    def feedback(self, world, stamp=None):
        """Request an image or await a specific acknowledgement from this reset."""
        started = time.monotonic()
        deadline = started + self.timeout
        retry = 0.
        while time.monotonic() < deadline:
            self.check_alive()
            if stamp is None and time.monotonic() >= retry:
                self.actions.send(WireAction(time.monotonic(), np.empty(0), "image_request").pack())
                retry = time.monotonic() + .5
            if self.obs.poll(200):
                obs = WireObservation.unpack(self.obs.recv())
                sim = obs.sim_state
                if sim["world_instance_id"] != world:
                    continue
                if sim.get("execution_complete"):
                    return None
                if (stamp is None and obs.images and obs.t >= started) or (stamp is not None and sim.get("action_time") == stamp):
                    return obs
        raise TimeoutError("Timed out waiting for a lockstep observation")

    def infer(self, obs, prompt, log):
        qpos = np.concatenate([obs.state[arm] for arm in ("left_arm", "right_arm")])
        state = qpos if self.solver is None else self.solver.fk_chunk(qpos)[0]
        request = dict(prompt=prompt, state=np.asarray(state, dtype=np.float32), images=obs.images)
        if self.extra_state:
            request["extra_state"] = {name: qpos[span] for name, span in self.extra_state.items()}
        start = time.monotonic()
        chunk = self.policy.infer(request)["actions"][:self.horizon]
        append_trial(log, dict(status="returned", duration_s=time.monotonic() - start))
        return chunk if self.solver is None else self.solver.solve_chunk(chunk, seed_qpos=qpos)

    def apply_action(self, world, action):
        stamp = time.monotonic()
        self.actions.send(WireAction(stamp, action, world_instance_id=world).pack())
        return self.feedback(world, stamp)

    def reset(self, world):
        """Restore the reference physical start state before opening the scored episode."""
        self.policy.reset()
        if self.solver:
            self.solver.reset()
        obs = self.feedback(world)
        if obs is None:
            raise RuntimeError("World completed during reset")
        current = np.concatenate([obs.state[arm] for arm in ("left_arm", "right_arm")])
        home = np.array([0., 1.58, .49, 1.15, 0., 0., 1.] * 2, dtype=np.float32)
        for action in np.linspace(current, home, num=100, dtype=np.float32):
            if self.apply_action(world, action) is None:
                raise RuntimeError("World completed during reset")

    def execute(self, world, prompt, log):
        while (obs := self.feedback(world)) is not None:
            for action in self.infer(obs, prompt, log):
                if self.apply_action(world, action) is None:
                    return
