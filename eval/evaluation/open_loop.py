"""Evaluate a websocket policy on recorded expert observations, in chunks of 10 frames."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from eva_sim.policy.client import connect_policy
from eva_sim.policy.fk import arx_x5_link6, dual_yam_tcp
from eval.evaluation.runtime import add_policy_arguments, policy_identity

ROOT = Path(__file__).resolve().parents[2]
HORIZON = 10
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
KINEMATICS = {"dual_yam": dual_yam_tcp, "arx_x5": arx_x5_link6}
# Both robots use the original simulation scales for expert deviation from
# constant-velocity extrapolation, in cm, degrees and gripper opening.
SIGMA = np.array([0.78, 1.76, 0.037])


def multiply(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    scalar = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    return np.concatenate((scalar, aw * bv + bw * av + np.cross(av, bv)), axis=-1)


def distances(x, y):
    """Position (cm), orientation (degrees) and gripper distances between states (..., 8)."""
    q, r = x[..., 3:7], y[..., 3:7]
    cos = np.abs(np.sum(q * r, axis=-1)) / (np.linalg.norm(q, axis=-1) * np.linalg.norm(r, axis=-1))
    return np.stack((100 * np.linalg.norm(x[..., :3] - y[..., :3], axis=-1),
                     np.degrees(2 * np.arccos(np.clip(cos, 0, 1))),
                     np.abs(x[..., 7] - y[..., 7])), axis=-1)


def extrapolate(prev, last, steps):
    """Continue linearly in position and gripper, repeating the last relative rotation."""
    out = last + steps * (last - prev)
    q0, q1 = (q / np.linalg.norm(q, axis=-1, keepdims=True)
              for q in (prev[..., 3:7], last[..., 3:7]))
    turn = multiply(q0 * [1, -1, -1, -1], q1)
    turn = np.where(turn[..., :1] < 0, -turn, turn)
    half = np.arccos(np.clip(turn[..., :1], -1, 1))
    axis = turn[..., 1:] / np.maximum(np.sin(half), 1e-12)
    step = np.concatenate((np.cos(steps * half), np.sin(steps * half) * axis), axis=-1)
    out[..., 3:7] = multiply(q1, step)
    return out


def displacement_sums(pred, expert):
    """Accumulate error (cm-equivalent) and constant-velocity surprise per full chunk and arm.

    Each chunk scores position, orientation and gripper opening in units of SIGMA and averages
    the three."""
    expert, pred = expert.reshape(-1, 2, 8), pred.reshape(-1, 2, 8)
    if len(expert) != len(pred) or len(expert) < 3 * HORIZON:
        raise ValueError("Expected one prediction per expert frame and at least three chunks")
    starts = np.arange(HORIZON, len(expert) - HORIZON + 1, HORIZON)
    steps = np.arange(1, HORIZON + 1)
    frames = starts[:, None] + steps - 1
    baseline = extrapolate(expert[starts - 2, None], expert[starts - 1, None], steps[:, None, None])
    error = (distances(pred[frames], expert[frames]) / SIGMA).mean(axis=(1, 3)) * SIGMA[0]
    weight = (distances(baseline, expert[frames]) / SIGMA).mean(axis=(1, 3))
    return error.sum(), error.size, np.sum(weight * error), weight.sum()


def episode_metadata(robot_type, row):
    """Map a held-out episode to the shared output columns."""
    if row.get("robot_id", robot_type) != robot_type:
        raise ValueError(f"Episode {row['episode_index']} disagrees with robot_type {robot_type!r}")
    if robot_type == "arx_x5":
        return dict(layout=row["slot_id"], task=row["task_id"], dimension=row["split"])
    return dict(layout=row["layout_uid"], task=row["task_code"], dimension=row["dimension"])


def score_episode(dataset, info, row, policy, action_space, *, vpp2_dense_history=False):
    index = row["episode_index"]
    fk = KINEMATICS[info["robot_type"]]
    metadata = episode_metadata(info["robot_type"], row)
    fields = dict(episode_index=index, episode_chunk=index // info["chunks_size"])
    state_key = "observations.state.qpos" if action_space == "joint" else "observations.state.eef"
    columns = list(dict.fromkeys([state_key, "observations.state.qpos", "action.eef"]))
    data = pq.read_table(dataset / info["data_path"].format(**fields), columns=columns)
    state, qpos, expert = (np.asarray(data[k].to_pylist()) for k in
                           (state_key, "observations.state.qpos", "action.eef"))
    n = len(data)
    pred = np.empty_like(expert)
    policy.reset()
    with ExitStack() as stack:
        streams = {}
        for cam in CAMERAS:
            path = dataset / info["video_path"].format(video_key=f"observation.images.{cam}", **fields)
            video = stack.enter_context(av.open(str(path)))
            if video.streams.video[0].frames != n:
                raise ValueError(f"Episode {index}: {cam} frame count differs from parquet")
            streams[cam] = video.decode(video=0)
        for start in range(0, n, HORIZON):
            first_frame = max(0, start - HORIZON + 1) if vpp2_dense_history else start
            observations = []
            for frame in range(first_frame, start + 1):
                images = {cam: next(stream).to_ndarray(format="rgb24") for cam, stream in streams.items()}
                observation = dict(images=images, state=state[frame], prompt=row["tasks"][0])
                if action_space == "ee":
                    observation["extra_state"] = dict(left_arm_joint_state=qpos[frame, :6].astype("f"),
                                                      right_arm_joint_state=qpos[frame, 7:13].astype("f"))
                observations.append(observation)
            if vpp2_dense_history:
                actions = policy.infer_with_vpp2_history(observations, end_frame=start)["actions"]
            else:
                actions = policy.infer(observations[0])["actions"]
            count = min(HORIZON, n - start)
            if len(actions) < count:
                raise ValueError(f"Policy returned {len(actions)} actions for {count} frames")
            pred[start:start + count] = fk(actions[:count]) if action_space == "joint" else actions[:count]
            if not vpp2_dense_history:
                for stream in streams.values():
                    for _ in range(count - 1):
                        next(stream)
    error, count, weighted, weight = displacement_sums(pred, expert)
    return dict(episode_index=index, **metadata, error_sum=error, chunk_arms=count,
                weighted_error_sum=weighted, weight_sum=weight)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    scores = []
    for task, group in sorted(tasks.items()):
        scores.append(dict(task=task, episodes=len(group),
                           ade_cm=sum(r["error_sum"] for r in group) / sum(r["chunk_arms"] for r in group),
                           iwde_cm=sum(r["weighted_error_sum"] for r in group) / sum(r["weight_sum"] for r in group)))
    scores.append(dict(task="__all__", episodes=len(rows), **{
        key: np.mean([r[key] for r in scores]) for key in ("ade_cm", "iwde_cm")}))
    return scores


def compare(runs):
    """Rank shared tasks, excluding action-transfer layouts only for simulation."""
    from scipy.stats import rankdata

    # The original simulation-only evaluator did not record robot_type.
    robots = {json.loads((run / "run.json").read_text()).get("robot_type", "dual_yam") for run in runs}
    if len(robots) != 1 or not robots.issubset(KINEMATICS):
        raise ValueError("Runs must use the same supported robot_type")
    simulation = robots == {"dual_yam"}
    samples, values = None, []
    for run in runs:
        with (run / "episodes.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if not simulation or "ACTION-TRANSFER" not in r["layout"]]
        keys = sorted((r["episode_index"], r["layout"], r["task"], r["dimension"], r["chunk_arms"])
                      for r in rows)
        if not keys or (samples is not None and keys != samples):
            raise ValueError("Runs must cover the same episodes, layouts, tasks and scored chunk counts")
        samples = keys
        for row in rows:
            for key in ("error_sum", "chunk_arms", "weighted_error_sum", "weight_sum"):
                row[key] = float(row[key])
        scores = summarize(rows)[:-1]
        values.append([[score["ade_cm"], score["iwde_cm"]] for score in scores])
    ranks = rankdata(values, axis=0, method="average").mean(axis=1)
    writer = csv.writer(sys.stdout)
    writer.writerow(["run", "tasks", "ade_mean_rank", "iwde_mean_rank"])
    for run, rank in zip(runs, ranks, strict=True):
        writer.writerow([run, len(values[0]), *rank])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/sim/eval",
                        help="Dual-YAM eval split or one ARX X5 eval category containing meta/info.json")
    parser.add_argument("--policy-type", choices=("xpolicylab", "openpi"), default="xpolicylab")
    parser.add_argument("--policy", default="127.0.0.1:19000", help="One host:port per concurrent worker")
    add_policy_arguments(parser)
    parser.add_argument("--action-space", choices=("joint", "ee"), default="joint")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rank", nargs="+", type=Path, metavar="RUN", help="compare completed run directories")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--max-episodes", type=int)
    selection.add_argument("--episode-index", type=int, help="Select one episode by its recorded episode_index")
    parser.add_argument("--vpp2-dense-history", action="store_true",
                        help="Replay all intervening expert frames to a VPP2 open-loop endpoint")
    args = parser.parse_args()
    if args.rank:
        if len(args.rank) < 2:
            parser.error("--rank needs two or more run directories")
        compare(args.rank)
        return
    if args.output is None:
        parser.error("inference requires --output")
    identity = policy_identity(parser, args)
    if args.vpp2_dense_history and (args.policy_type, args.action_space) != ("xpolicylab", "ee"):
        parser.error("--vpp2-dense-history requires --policy-type xpolicylab --action-space ee")
    info_path = args.dataset / "meta/info.json"
    if not info_path.is_file():
        parser.error(f"Missing {info_path}. For ARX X5 select a single datasets/real/eval/<category>.")
    info_bytes = info_path.read_bytes()
    info = json.loads(info_bytes)
    robot_type = info.get("robot_type")
    if robot_type not in KINEMATICS:
        parser.error(f"Unsupported robot_type {robot_type!r} in {info_path}. Expected dual_yam or arx_x5.")
    episode_bytes = (args.dataset / "meta/episodes.jsonl").read_bytes()
    episodes = [json.loads(s) for s in episode_bytes.splitlines()]
    if args.episode_index is not None:
        episodes = [row for row in episodes if row["episode_index"] == args.episode_index]
        if len(episodes) != 1:
            parser.error(f"Expected exactly one episode with episode_index {args.episode_index} in {args.dataset}")
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--max-episodes must be positive")
    episodes = episodes[:args.max_episodes]
    if not episodes:
        parser.error("no episodes selected")
    endpoints = args.policy.split(",")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        **identity, policy_type=args.policy_type, policy_endpoints=endpoints,
        robot_type=robot_type, eef_link="link6" if robot_type == "arx_x5" else "tcp",
        scoring_sigma=SIGMA.tolist(),
        action_space=args.action_space, horizon=HORIZON, vpp2_dense_history=args.vpp2_dense_history,
        dataset=str(args.dataset.resolve()), info_sha256=sha256(info_bytes).hexdigest(),
        episodes_sha256=sha256(episode_bytes).hexdigest(),
        episode_indices=[row["episode_index"] for row in episodes],
    )
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def run(endpoint, shard):
        host, port = endpoint.rsplit(":", 1)
        with closing(connect_policy(args.policy_type, host, int(port), args.action_space)) as client:
            return [score_episode(args.dataset, info, row, client, args.action_space,
                                  vpp2_dense_history=args.vpp2_dense_history) for row in shard]
    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        jobs = [pool.submit(run, ep, episodes[i::len(endpoints)]) for i, ep in enumerate(endpoints)
                if i < len(episodes)]
        rows = sorted((r for job in jobs for r in job.result()), key=lambda r: r["episode_index"])
    write_csv(args.output / "episodes.csv", rows)
    write_csv(args.output / "scores.csv", summarize(rows))
    if robot_type == "dual_yam":
        demonstrated = [r for r in rows if "ACTION-TRANSFER" not in r["layout"]]
        if demonstrated:
            write_csv(args.output / "demonstrated_tasks.csv", summarize(demonstrated))


if __name__ == "__main__":
    main()
