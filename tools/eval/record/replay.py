"""Play recorded Newton state back without advancing the solver."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import deque
from contextlib import ExitStack, closing
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from heapq import merge
from itertools import groupby
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

from bench.core.paths import SUITES, canonical_task_selector
from bench.core.task import TaskPackage
from bench.core.verify import GraphScore, task_graph
from sim import Env
from sim.render.rtx import REPLAY_RESOLUTION, RtxRenderer
from sim.render.sensors import Camera
from sim.render.video import REPLAY_CAMERAS, ObservationVideo, camera_strip
from sim.utils import REPO
from sim.utils.tools import ToolCameras
from tools.eval.record.recording import restore_frame, state_layout
from tools.eval.record.recording_data import PARTICLE_STREAM, read_events, read_frames
from tools.eval.rubrics import (
    RUBRIC_INPUT_SCHEMA,
    RUBRIC_STREAM,
    RUBRICS_ARCHIVE,
    MissingRubricInput,
    RubricScene,
    RubricSource,
    archived_rubrics,
    particle_field,
    rubric_version_id,
)
from tools.eval.run.runtime import durable_write, json_value, write_json
from tools.eval.run.seed import (
    CUBLAS_WORKSPACE_CONFIG,
    configure_simulation_seed,
    ensure_process_seed_environment,
)
from tools.eval.run.task_config import EvaluationTasks
from tools.eval.run.worker import configured_task, episode_term, frame_zero_result


class ObserverRenderer(RtxRenderer):
    """Publish the recorded world-space USD camera pose with the restored body transforms."""

    def sync(self, body_q, *, pending=None):
        super().sync(body_q, pending=pending)
        api = self._ovstage
        matrix = np.ascontiguousarray(self.view.T, dtype=np.float64)
        tensor = api.make_dltensor(
            matrix, dtype=api.numpy_to_dldatatype(matrix.dtype, lanes=16), shape=[1], ndim=1
        )
        op = self.stage.write_attribute(
            self.observer,
            "omni:xform",
            self.ordinal,
            tensor,
            is_array=False,
            semantic=api.AttributeSemantic.MATRIX,
        )
        if pending is None:
            op.wait()
        else:
            pending.append((matrix, tensor, op))


def play_third_person(folder, target, device, frame=None):
    """Replay the solution's sampled states, camera cuts and original presentation times."""
    if target.exists():
        raise FileExistsError(target)
    solution = folder / "solution"
    source = solution / "replay"
    track = json.loads((source / "observer.json").read_bytes())
    meta = json.loads((solution / "render.json").read_bytes())
    binding = track["binding"]
    seed = ensure_process_seed_environment(binding["seed"])
    configure_simulation_seed(seed)
    package = TaskPackage.read(folder / "task.toml")
    info = package.config["task"]
    if (
        track["trajectory_id"] != meta["trajectory_id"]
        or binding != meta["binding"]
        or binding["revision"] != info["revision"]
        or binding["layout_revision"] != info["opening_revision"]
        or binding["rubrics_revision"] != sha256(package.rubrics_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Observer recording does not match the solution or task package")
    steps, ticks = track["frames"], track["ticks"]
    views = np.asarray(track["views"], dtype=np.float64)
    if (
        not steps
        or len(steps) != len(ticks)
        or ticks[0] != 0
        or np.any(np.diff(ticks) <= 0)
        or views.shape != (len(steps), 4, 4)
        or not np.isfinite(views).all()
    ):
        raise ValueError("Invalid observer track")
    if frame is not None and frame not in steps:
        raise ValueError(f"No observer sample at control frame {frame}")
    cuts = set(track["cut_frames"])
    camera = Camera(
        "observer",
        "observer",
        None,
        None,
        (0, 0, 0, 0, 0, 0, 1),
        track["focal_length"],
        track["horizontal_aperture"],
        (0.025, 100.0),
        REPLAY_RESOLUTION,
        world_space=True,
    )
    task = package.task()
    setup = replace(task, robot=task.robot.replace(cameras=(camera,)))
    with (
        closing(Env(device=device, render=False, seed=seed)) as env,
        TemporaryDirectory(dir=target.parent) as tmp,
    ):
        env.reset_scene(task, render=False)
        output = Path(tmp) / "third_person.mp4"
        with (
            closing(ObserverRenderer(setup, env.physics)) as renderer,
            closing(read_frames(source / "states.frames")) as states,
        ):
            renderer.observer = renderer.query([renderer.cameras[0][1]])
            video = ObservationVideo(output, 1 / track["rate"], crf=14)
            end = 0
            try:
                for j, (expected, (step, streams)) in enumerate(zip(steps, states, strict=True)):
                    if step != expected:
                        raise ValueError(f"Expected control frame {expected}, got {step}")
                    if frame is not None and step != frame:
                        continue
                    if env.physics.model.particle_count and "particles" not in streams:
                        raise ValueError(f"Missing particle state at frame {step}")
                    if env.physics.behaviors and "behaviors" not in streams:
                        raise ValueError(f"Missing behavior state at frame {step}")
                    restore_frame(env.physics, step, streams)
                    env.refresh()
                    if j in cuts:
                        renderer.reset()
                    renderer.view = views[j]
                    tick = ticks[j] if frame is None else 0
                    video.append(renderer.render(env)[0], tick)
                    end = tick + 1
                    if frame is not None:
                        break
            finally:
                video.close(end)
        target.hardlink_to(output)


def load_attempt(path, header=None, *, rubric_source=None):
    if header is None:
        header = json.loads((path / "attempt.json").read_text())
    trial = header["trial"]
    evaluation = header["evaluation"]
    if "physics_hz" not in trial and "physics_hz" in evaluation:
        trial = dict(
            trial,
            control_hz=evaluation["control_hz"],
            physics_hz=evaluation.get("integration_hz", evaluation["physics_hz"]),
        )
    original = header["config_path"]
    if package := header.get("config_package"):
        original = str((path / package).resolve(strict=True))
    if rubric_source is None and "authored_blob" in header["rubrics_version"]:
        rubric_source = archived_rubrics(path, header["rubrics_version"]["authored_blob"])
    tasks = EvaluationTasks(
        original,
        trial["split"],
        snapshot=path / header.get("config_snapshot", "config.yaml"),
        rubric_source=rubric_source,
    )
    task, _ = tasks.resolve(trial)
    return header, configured_task(task, trial, evaluation["render_profile"]), tasks


def recorded_frames(path, selected=None):
    def records(source):
        return ((frame, source.stem, state) for frame, state in read_frames(source))

    streams = [
        records(source)
        for source in (path / "data").glob("*.frames")
        if source.name != Path(RUBRIC_STREAM).name
    ]
    for frame, group in groupby(merge(*streams, key=lambda row: row[0]), key=lambda row: row[0]):
        if selected is None or selected == frame:
            yield frame, {name: value for _, name, value in group}
        if selected is not None and frame >= selected:
            return


def open_scene(header, task, device):
    configure_simulation_seed(header["seed"])
    os.environ.setdefault("SIM_RENDERER", header["evaluation"]["renderer"])
    env = Env(
        obs_exclude=("privileged",),
        device=device,
        seed=header["seed"],
        render=False,
        visuals=bool(task.robot.source and task.robot.visual_usd),
    )
    try:
        env.reset_scene(task, render=False)
        expected = header["state_layout"]
        actual = state_layout(env.physics)
        changed = [name for name in actual.keys() & expected.keys() if actual[name] != expected[name]]
        if changed:
            message = f"Recorded scene layout differs in {', '.join(sorted(changed))}"
            robot = task.robot
            base = robot.planar_base
            if (
                robot.assembly_usd
                and base
                and "joint_labels" in changed
                and set(expected["joint_labels"]).isdisjoint(
                    f"/rig/{base.name}/{name}" for name in base.joints
                )
            ):
                message += (
                    ". The recording predates the planar base. Use the original simulator version "
                    "for four-wheel recordings or record a new episode with planar commands."
                )
            raise ValueError(message)
    except BaseException:
        env.close()
        raise
    return env


def dump_state(path, target, frame):
    for _, streams in recorded_frames(path, frame):
        arrays = {
            f"{component}.{name}": value
            for component, stream in streams.items()
            for name, value in stream.items()
            if isinstance(value, np.ndarray)
        }
        scalars = {
            component: to_json(stream) for component, stream in streams.items() if component == "behaviors"
        }
        scalars.update(
            frame=frame,
            sim_time=streams.get("rigid", {}).get("sim_time"),
            verification=streams.get("rigid", {}).get("verification"),
        )
        with target.open("xb") as sink:
            np.savez_compressed(sink, **arrays, metadata=json.dumps(json_value(scalars)))
        return
    raise ValueError(f"No recording at frame {frame}")


def to_json(value):
    if isinstance(value, np.ndarray):
        return to_json(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            return [[to_json(key), to_json(item)] for key, item in value.items()]
        return {key: to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, deque, set)):
        return [to_json(item) for item in value]
    return value


def play(args, header, task, *, three_views=False):
    with ExitStack() as resources:
        env = resources.enter_context(closing(open_scene(header, task, args.device)))
        full_playback = args.frame is None
        if env.physics.model.particle_count and (
            not header["evaluation"]["record_particle_state"]
            or (full_playback and header["evaluation"]["particle_state_stride"] != 1)
        ):
            raise ValueError("Exact playback requires particle state at every frame of a particle scene")
        if env.physics.behaviors and not header["evaluation"]["record_behavior_state"]:
            raise ValueError("Exact playback requires behavior state for this task")
        if args.video is not None:
            backend = "rtx" if three_views else None
            cameras = resources.enter_context(closing(ToolCameras(env, header["seed"], backend=backend)))
            names = tuple(sensor.name for sensor in task.image_sensors)
            if not names:
                raise ValueError("The recorded task has no image sensors")
            if args.camera is not None and args.camera not in names:
                raise ValueError(f"Unknown camera {args.camera!r}; expected one of {', '.join(names)}")
            if three_views and not set(REPLAY_CAMERAS).issubset(names):
                raise ValueError(f"Three-view replay requires {', '.join(REPLAY_CAMERAS)}")
            camera = args.camera or names[0]
            if args.video.exists():
                raise FileExistsError(args.video)
            video = ObservationVideo(args.video, 1 / args.fps)
            output_index = 0
            resources.callback(lambda: video.close(output_index))
            tick = Fraction(str(args.fps)) / Fraction(str(task.control_hz))
        previous_frame = None
        for frame, streams in recorded_frames(args.attempt_dir, args.frame):
            if previous_frame is not None and frame != previous_frame + 1:
                raise ValueError(f"State streams skipped frame {previous_frame + 1}")
            previous_frame = frame
            if env.physics.model.particle_count and "particles" not in streams:
                raise ValueError(f"Missing particle state at frame {frame}")
            restore_frame(env.physics, frame, streams)
            env.refresh()
            if args.video is not None and (args.frame is None or args.frame == frame):
                target_index = ceil((frame + 1) * tick) if args.frame is None else 1
                if output_index < target_index:
                    requested = REPLAY_CAMERAS if three_views else (camera,)
                    images = dict(cameras.render(env.observe(render=False), cameras=requested).images)
                    rgb = (
                        camera_strip(tuple(images[name] for name in REPLAY_CAMERAS))
                        if three_views
                        else images[camera]
                    )
                    while output_index < target_index:
                        video.append(rgb, output_index)
                        output_index += 1
        if previous_frame is None:
            raise ValueError("No recorded state frames selected")


def score_frames(path, header, task, device, conditions):
    """Drive the regular GraphScore from the archived callback inputs."""
    spec = header.get("rubric_inputs")
    if spec is None:
        raise MissingRubricInput("Missing rubric_inputs metadata and callback input stream")
    if spec["schema"] != RUBRIC_INPUT_SCHEMA:
        raise MissingRubricInput(f"Unsupported scoring input schema {spec['schema']}")
    source = path / spec["path"]
    if not source.is_file():
        raise MissingRubricInput(f"Missing {source.name}")
    settle = header.get("settle")
    end_frame = header["sim_steps_used"]
    if not settle or settle["end_frame"] != end_frame or settle["start_frame"] + settle["steps"] != end_frame:
        raise MissingRubricInput("Missing or inconsistent settle frame range")
    with (
        closing(open_scene(header, task, device)) as env,
        closing(read_frames(source)) as frames,
        closing(read_frames(path / "data" / PARTICLE_STREAM)) as particles,
    ):
        scene = RubricScene(env, recording=False)
        term = GraphScore(task, conditions)
        initial = GraphScore(task, conditions)
        observer = term.physics_substep
        substeps = spec["substeps"]
        if substeps and substeps != env.physics.decimation:
            raise MissingRubricInput("Recorded substep count differs from the scene decimation")
        if observer is not None and not substeps:
            raise MissingRubricInput("Current scoring requires physics substeps missing from this archive")
        schedule = tuple(("substep", i) for i in range(1, substeps + 1)) + (("update", 0),)
        for expected_frame in range(end_frame + 1):
            row = next(frames, None)
            if row is None or row[0] != expected_frame:
                raise MissingRubricInput(f"Missing score input at control frame {expected_frame}")
            frame, data = row
            samples = data["samples"]
            expected = (("reset", 0), ("initial_reset", 0), ("initial_update", 0)) if not frame else schedule
            actual = tuple((phase, substep) for phase, substep, _ in samples)
            if actual != expected:
                raise MissingRubricInput(
                    f"Incomplete callback schedule at frame {frame}: expected {expected}, recorded {actual}"
                )
            resolve_particle_references(frame, samples, particles)
            for phase, substep, values in samples:
                view = scene.begin(frame, phase, substep, values)
                if phase == "substep":
                    if observer is not None:
                        observer(view, substep)
                elif phase == "update":
                    term.update(view)
                elif phase == "reset":
                    term.reset(view)
                elif phase == "initial_reset":
                    initial.reset(view)
                else:
                    initial.update(view)
            if not frame:
                yield frame, data["initial_result"], frame_zero_result(initial)
            else:
                yield frame, None, episode_term(term, final=frame == end_frame and bool(term.graph().nodes))
        if next(frames, None) is not None:
            raise ValueError(f"Scoring stream contains records after terminal frame {end_frame}")


def resolve_particle_references(frame, samples, particles):
    """Replace score references with arrays and views from the matching replay frame."""
    references = [
        (values, key, field)
        for _, _, values in samples
        for key, value in values.items()
        if value is None and (field := particle_field(key))
    ]
    if not references:
        return
    row = next(((index, values) for index, values in particles if index >= frame), None)
    if row is None or row[0] != frame:
        raise MissingRubricInput(f"Missing particle state referenced at control frame {frame}")
    for values, key, field in references:
        array = row[1][field]
        if len(parts := key.split("/", 2)) == 3:
            span = slice(*(None if part == "None" else int(part) for part in parts[2].split(":")))
            array = array[span]
        values[key] = array


def scoring_source(path, header, shared, *, verify):
    """Keep the recorded scene but select the exact task script for this scoring pass."""
    recorded = header.get("rubrics_version") or {}
    if verify:
        if blob := recorded.get("authored_blob"):
            return shared.with_authored(archived_rubrics(path, blob), recorded.get("authored_path"))
        return shared
    config = Path(canonical_task_selector(header["config_path"]))
    # A run copied from another checkout must use this checkout's suite.
    if config.parts[-5:-3] == ("bench", "suites"):
        config = SUITES.joinpath(*config.parts[-3:])
    package = TaskPackage.read(config.resolve())
    if package.config["task"]["id"] != header["trial"]["task_item_id"]:
        raise ValueError(f"Current task identity differs from the recording at {config}")
    if not (script := package.rubrics_path):
        if recorded.get("authored_blob"):
            raise MissingRubricInput(f"No current task rubric at {config}")
        return shared
    return shared.with_authored(script.read_bytes(), os.path.relpath(script, REPO))


def score_attempt(path, header, source, device, *, verify=False, verdicts=None):
    if not header["reward_valid"] or not header["complete"]:
        raise ValueError(f"Attempt has no valid score ({header['error_type']})")
    original_version = header.get("rubrics_version")
    if original_version is None:
        raise MissingRubricInput("Missing rubrics_version in attempt.json and raw Rubric input metadata")
    original = header["final_term_result"]
    # The simulator can reproduce only the automatic judgment preceding a video review.
    if verify and original_version.get("review_version"):
        if "automatic_term_result" not in header:
            raise MissingRubricInput("Video review has no automatic verdict for this scoring version")
        original = header["automatic_term_result"]
    same = source.matches(original_version)
    version = source.version()
    if verify and not same:
        raise ValueError(
            f"Verification requires {rubric_version_id(original_version)}, loaded {version['id']}"
        )
    schema = (header.get("rubric_inputs") or {}).get("schema")
    if same and not verify and verdicts is None and schema == RUBRIC_INPUT_SCHEMA:
        return "unchanged", original["score"], original["score"]
    _, task, tasks = load_attempt(path, header, rubric_source=source.authored)
    conditions = tasks.scoring(task)
    if tasks.authored_for(header["trial"]) != source.authored:
        raise MissingRubricInput("Loaded task rubric differs from requested scoring source")
    graph = task_graph(task, conditions)
    archived_graph = json.loads((path / "task_graph.json").read_text())
    if archived_graph.pop("rubrics_version", None) != original_version:
        raise MissingRubricInput("Scoring versions in task_graph.json and attempt.json disagree")
    if verify and score_json(archived_graph) != score_json(graph):
        raise ValueError("Task graph differs under the original scoring version")
    rigid_path = path / "data/rigid.frames"
    with ExitStack() as stack:
        frames = stack.enter_context(closing(score_frames(path, header, task, device, conditions)))
        rigid = (
            stack.enter_context(closing(read_frames(rigid_path)))
            if (verify or verdicts is not None) and rigid_path.exists()
            else None
        )
        for frame, recorded, result in frames:
            if rigid is not None:
                row = next(rigid, None)
                if row is None or row[0] != frame:
                    raise ValueError(f"Missing rigid result at control frame {frame}")
                recorded = row[1]["verification"]
            if frame == header["sim_steps_used"]:
                recorded = original
            if verify and recorded is not None:
                compare_results(recorded, result, frame)
            if verdicts is not None:
                verdicts.write(
                    json.dumps(
                        dict(
                            frame=frame,
                            recorded=recorded,
                            replayed=result,
                            original_rubrics_version=original_version,
                            rubrics_version=version,
                        )
                    )
                    + "\n"
                )
    if not verify and verdicts is None:
        destination = path / "regrades" / f"{source.authored_blob or 'shared'}-{source.tree}"
        destination.mkdir(parents=True, exist_ok=True)
        snapshot = destination / RUBRICS_ARCHIVE
        durable_write(snapshot, source.archive_bytes())
        version = source.version(snapshot.relative_to(path).as_posix())
        graph["rubrics_version"] = version
        old = {node["name"]: node for node in original["checks"]}
        new = {node["name"]: node for node in result["checks"]}
        changes = [
            dict(
                name=name,
                original=old.get(name),
                regraded=new.get(name),
                credit_delta=new[name]["credit"] - old[name]["credit"]
                if name in old and name in new
                else None,
            )
            for name in dict.fromkeys((*old, *new))
            if score_json(old.get(name)) != score_json(new.get(name))
        ]
        record = dict(
            rubrics_version=version,
            original_rubrics_version=original_version,
            task_graph=graph,
            result=result,
            original_score=original["score"],
            score_delta=result["score"] - original["score"],
            node_changes=changes,
        )
        latest = path / "regrade.json"
        if latest.is_file():
            previous = latest.read_bytes()
            prior_snapshot = (json.loads(previous).get("rubrics_version") or {}).get("snapshot")
            if not prior_snapshot or not prior_snapshot.startswith("regrades/"):
                # Older runs kept their only regrade result in this file.
                legacy = Path(mkdtemp(prefix="legacy-", dir=destination.parent))
                durable_write(legacy / "regrade.json", previous)
        write_json(destination / "regrade.json", record)
        write_json(latest, record)
    return "verified" if verify else "regraded", original["score"], result["score"]


def compare_results(original, result, frame):
    if score_json(original) != score_json(result):
        fields = [
            key
            for key in original.keys() | result.keys()
            if score_json(original.get(key)) != score_json(result.get(key))
        ]
        raise ValueError(f"Score differs at frame {frame} in {', '.join(sorted(fields))}")


def score_json(value):
    return json.dumps(json_value(value), sort_keys=True, separators=(",", ":"))


def attempts(run):
    if (run / "attempt.json").is_file():
        yield run
        return
    ledger = run / "meta/episode.jsonl"
    if not ledger.is_file():
        raise ValueError(f"Missing {ledger}")
    for row in read_events(ledger):
        if paths := row["attempt_paths"]:
            yield run / paths[-1]


def batch_score(roots, device, *, verify):
    shared = RubricSource.read(REPO)
    failures = 0
    print(f"{'Task':<32} {'Original':>8} {'Current':>8} {'Change':>8}  Status / Attempt", flush=True)
    for root in roots:
        try:
            paths = tuple(attempts(root))
            if not paths:
                raise ValueError("Run has no attempts")
        except (OSError, ValueError, KeyError) as error:
            print(f"{'-':<32} {'-':>8} {'-':>8} {'-':>8}  {error}  {root}", flush=True)
            failures += 1
            continue
        for path in paths:
            try:
                header = json.loads((path / "attempt.json").read_text())
                case = header["trial"]["task_item_id"]
                if not header["reward_valid"]:
                    print(
                        f"{case:<32} {'-':>8} {'-':>8} {'-':>8}  invalid: {header['error_type']}  {path}",
                        flush=True,
                    )
                    continue
                seed = str(header["seed"])
                source = scoring_source(path, header, shared, verify=verify)
                recorded = header.get("rubrics_version") or {}
                needs_scene = (
                    verify
                    or not source.matches(recorded)
                    or (header.get("rubric_inputs") or {}).get("schema") != RUBRIC_INPUT_SCHEMA
                )
                if needs_scene and (
                    os.environ.get("PYTHONHASHSEED") != seed
                    or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG
                ):
                    mode = "--verify-regrade" if verify else "--regrade"
                    child = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "tools.eval.record.replay",
                            str(path),
                            mode,
                            "--device",
                            device,
                        ],
                        env={
                            **os.environ,
                            "PYTHONHASHSEED": seed,
                            "CUBLAS_WORKSPACE_CONFIG": CUBLAS_WORKSPACE_CONFIG,
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    lines = child.stdout.splitlines()
                    print(lines[-1] if len(lines) > 1 else child.stderr, flush=True)
                    failures += bool(child.returncode)
                    continue
                status, old, new = score_attempt(path, header, source, device, verify=verify)
                print(
                    f"{case:<32} {old:8.4f} {new:8.4f} {new - old:+8.4f}  {status}  "
                    f"{rubric_version_id(recorded)} -> {source.version()['id']}  {path}",
                    flush=True,
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"{'-':<32} {'-':>8} {'-':>8} {'-':>8}  {error}  {path}", flush=True)
                failures += 1
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "attempt_dir", type=Path, help="attempt directory, or task directory for --third-person"
    )
    parser.add_argument("other_dirs", nargs="*", type=Path, help="additional run or attempt directories")
    parser.add_argument("--frame", type=int, help="recorded control frame for dump or single-frame video")
    parser.add_argument("--dump", type=Path, help="write the selected state to a NumPy NPZ")
    parser.add_argument("--video", type=Path, help="write one camera to an MP4")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--camera")
    camera.add_argument("--three-views", action="store_true", help="combine the head and both wrist cameras")
    camera.add_argument(
        "--third-person", action="store_true", help="render solution/replay at its recorded times"
    )
    parser.add_argument("--fps", type=float, help="output frames per second for attempt videos (default 1)")
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--rejudge", type=Path, help="write exact frame-by-frame scoring results as JSONL")
    scoring.add_argument(
        "--regrade", action="store_true", help="regrade with the current task script and shared scoring code"
    )
    scoring.add_argument(
        "--verify-regrade", action="store_true", help="verify exact replay under the original scoring tree"
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.third_person:
        if (
            not args.video
            or args.other_dirs
            or args.fps is not None
            or any((args.dump, args.rejudge, args.regrade, args.verify_regrade))
        ):
            parser.error("--third-person requires one task directory, --video and optionally --frame")
        play_third_person(args.attempt_dir, args.video, args.device, args.frame)
        return
    if args.fps is None:
        args.fps = 1
    if args.fps <= 0 or not np.isfinite(args.fps) or (args.frame is not None and args.frame < 0):
        parser.error("fps must be positive and frame must be nonnegative")
    if args.dump and args.frame is None:
        parser.error("--dump requires --frame")
    if args.regrade or args.verify_regrade:
        if args.video or args.dump or args.frame is not None:
            parser.error("batch scoring accepts run or attempt directories")
        raise SystemExit(
            batch_score((args.attempt_dir, *args.other_dirs), args.device, verify=args.verify_regrade)
        )
    if args.other_dirs:
        parser.error("multiple directories require --regrade or --verify-regrade")
    if args.rejudge or args.video:
        metadata = json.loads((args.attempt_dir / "attempt.json").read_text())
        ensure_process_seed_environment(metadata["seed"])
    if args.dump:
        dump_state(args.attempt_dir, args.dump, args.frame)
    if args.rejudge:
        source = scoring_source(args.attempt_dir, metadata, RubricSource.read(REPO), verify=False)
        with args.rejudge.open("x") as verdicts:
            score_attempt(args.attempt_dir, metadata, source, args.device, verdicts=verdicts)
    if args.video:
        play(args, *load_attempt(args.attempt_dir, metadata)[:2], three_views=args.three_views)
    elif not args.dump and not args.rejudge:
        print((args.attempt_dir / "attempt.json").read_text(), end="")


if __name__ == "__main__":
    main()
