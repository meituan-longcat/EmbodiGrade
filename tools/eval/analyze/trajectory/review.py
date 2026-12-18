"""Review archived evaluation episodes with an LLM.

Usage: python -m tools.eval.analyze.trajectory.review --review-provider NAME --review-model MODEL RUN
Writes review.json beside each attempt.json and review_summary.md per reviewed root.
"""

import argparse
import io
import json
import os
import re
import tomllib
from base64 import b64encode
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from urllib.parse import quote

import av
import httpx

from tools.agent.core.agent import Provider, cost, model_usage
from tools.agent.core.trajectory import FILENAME, read_trajectory
from tools.agent.core.transcript import assemble
from tools.eval.run.runtime import durable_write, write_json

PROMPT_PATH = Path(__file__).with_name("prompt.md")
RUBRIC_PATH = Path(__file__).with_name("rubric.toml")
VERDICTS = ("pass", "fail")
INPUT_TOKENS = 240_000
OUTPUT_TOKENS = 32_768
MESSAGE_OVERHEAD = 128
IMAGE_TOKENS = 1_500
WORKERS = min(4, max(1, (os.cpu_count() or 1) // 4))
OVERVIEW_CAMERA = "observation.images.cam_high"
OVERVIEW_FRAMES = 12
JPEG_QUALITY = 80
FRAMES_HEADING = (
    "# Video frames\n\n"
    "Overview camera at evenly spaced simulation steps, then the last frame of each wrist camera."
)
TRANSCRIPT_HEADING = (
    "# Transcript\n\n`L<n>` is the ATIF step number; dotted numbers point to sub-agent steps.\n\n"
)
OUTPUT_REMINDER = "\n\nEnd of transcript. Return the JSON object defined in the system message."
IMAGE_TYPES = {"image", "image_url", "input_image", "output_image"}
IMAGE_URL = re.compile(r"data:image/[^,\s]+,[a-zA-Z0-9+/=_%-]+")
TOOL_ERROR = re.compile(
    r"<tool_use_error>|(?:^|\n)(?:error\b|exit code [1-9]|process exited with code [1-9]|traceback \()",
    re.I,
)
ROBOT_PREFIXES = ("mcp__robot__", "mcp_robot_")
JSON_DECODER = json.JSONDecoder()


@dataclass(frozen=True)
class Evidence:
    text: str
    required: bool


@dataclass(frozen=True)
class Selection:
    text: str
    kept: int
    total: int


@dataclass(frozen=True)
class Frame:
    camera: str
    video_frame: int
    step: int
    seconds: float
    jpeg: bytes

    @property
    def label(self):
        return f"{self.camera} @ step {self.step} ({self.seconds:.1f} s)"

    def record(self):
        return {"camera": self.camera, "video_frame": self.video_frame, "step": self.step}


@dataclass
class Attempt:
    run: Path
    path: Path
    model: str
    metadata: dict
    review: dict | None = None
    selection: Selection | None = None

    @property
    def valid(self):
        return self.metadata["reward_valid"]

    @property
    def success(self):
        return self.metadata["final_term_result"]["success"]


class TranscriptEvidence:
    """Project ATIF steps into numbered text evidence for the reviewer."""

    def __init__(self, path: Path):
        self.path = path

    def read(self) -> list[Evidence]:
        return list(self.trajectory(read_trajectory(self.path)))

    def trajectory(self, trajectory, prefix=""):
        children = {child["trajectory_id"]: child for child in trajectory.get("subagent_trajectories", ())}
        for step in trajectory["steps"]:
            address = f"{prefix}{step['step_id']}"
            for kind, value, required in self.consume(step):
                yield Evidence(f"L{address} {kind} {compact(without_images(value))}", required)
            refs = (
                ref
                for result in step.get("observation", {}).get("results", ())
                for ref in result.get("subagent_trajectory_ref", ())
            )
            for index, ref in enumerate(refs, 1):
                yield from self.trajectory(children[ref["trajectory_id"]], f"{address}.{index}.")

    def consume(self, step):
        extra = step.get("extra", {})
        source = step["source"]
        message = step["message"]
        if context := extra.get("context_management"):
            yield "context_management", context, True
        if message:
            event = extra.get("event", source)
            yield event, message, event.endswith("error") or event == "cost_exhausted"
        if thought := step.get("reasoning_content"):
            yield "reasoning", thought, False
        if error := extra.get("error"):
            yield "model_error", error, True
        calls = {call["tool_call_id"]: call for call in step.get("tool_calls", ())}
        for call in calls.values():
            name = call["function_name"]
            yield "tool_call", call, not name.startswith(ROBOT_PREFIXES)
        results = step.get("observation", {}).get("results", ())
        executed = {
            result["source_call_id"]: robot_packet(result["content"])
            for result in results
            if result.get("extra", {}).get("origin") == "robot"
        }
        for result in results:
            if "content" not in result:
                continue
            content = result["content"]
            details = result.get("extra", {})
            call_id = result.get("source_call_id")
            if call_id is None:
                yield "context", content, False
                continue
            robot = details.get("origin") == "robot"
            if not robot and call_id in executed and replayed_robot_reply(content, executed[call_id]):
                continue
            name = calls[call_id]["function_name"]
            data = {"id": call_id, "name": name, "content": content}
            is_error = details.get("is_error") or result_text_has_error(content)
            if robot:
                packet = executed[call_id]
                if errors := list(result_errors(packet)):
                    yield "robot_error", {"id": call_id, "name": name, "errors": errors}, True
                yield "robot_result", {"id": call_id, "name": name, "result": packet}, False
            else:
                yield "tool_error" if is_error else "tool_result", data, bool(is_error)


class Reviewer:
    def __init__(self, provider: Provider, input_tokens: int):
        self.provider = provider
        self.input_tokens = input_tokens
        prompt, rubric = PROMPT_PATH.read_bytes(), RUBRIC_PATH.read_bytes()
        settings = json.dumps([input_tokens, provider.endpoint, provider.defaults], sort_keys=True)
        self.revision = sha256(prompt + rubric + FRAMES_HEADING.encode() + settings.encode()).hexdigest()[:12]
        rubric_text = rubric.decode()
        self.rubric = tomllib.loads(rubric_text)
        schema = {
            "criteria": {
                criterion["name"]: {"verdict": "pass", "rationale": "Cite evidence from this episode."}
                for criterion in self.rubric["criteria"]
            },
            "failure_mode": None,
        }
        self.system = (
            f"{prompt.decode()}\n# Rubric\n\n```toml\n{rubric_text}```\n\n"
            f"# JSON structure\n\n```json\n{compact(schema)}\n```\n"
        )
        self.spends = []

    def review(self, client: httpx.Client, attempt: Attempt):
        graph = json.loads(attempt.path.with_name("task_graph.json").read_bytes())
        meta = attempt.metadata
        data = {
            "task_prompt": meta["trial"]["prompt"],
            "reference_image": "given to the model, not forwarded" if meta["reference_image"] else "none",
            "attempt": {
                key: meta[key]
                for key in ("error_type", "reward_valid", "stop_reason", "error", "final_term_result")
            },
            "task_graph": graph,
        }
        introduction = f"# Episode data\n\n```json\n{compact(data)}\n```\n\n{FRAMES_HEADING}"
        frames = sample_frames(attempt.path.parent, meta)
        content = [{"type": "text", "text": self.provider.redact(introduction)}]
        for frame in frames:
            content.append({"type": "text", "text": frame.label})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + b64encode(frame.jpeg).decode()},
                }
            )
        transcript = attempt.path.parent / "agent" / FILENAME
        text_overhead = sum(
            len(part.encode())
            for part in (
                self.system,
                introduction,
                TRANSCRIPT_HEADING,
                OUTPUT_REMINDER,
                *(frame.label for frame in frames),
            )
        )
        budget = self.input_tokens - text_overhead - IMAGE_TOKENS * len(frames) - MESSAGE_OVERHEAD
        attempt.selection = select(TranscriptEvidence(transcript).read(), budget)
        content.append(
            {
                "type": "text",
                "text": self.provider.redact(TRANSCRIPT_HEADING + attempt.selection.text + OUTPUT_REMINDER),
            }
        )
        with client.stream(
            "POST",
            self.provider.endpoint,
            headers=self.provider.upstream_headers(httpx.Request("POST", self.provider.endpoint)),
            json={
                **self.provider.defaults,
                "model": self.provider.name,
                "messages": [
                    {"role": "system", "content": self.system},
                    {"role": "user", "content": content},
                ],
                "max_tokens": OUTPUT_TOKENS,
                "response_format": {"type": "json_object"},
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as response:
            response.raise_for_status()
            reply = assemble(self.provider.protocol, stream_events(response))
        tokens = model_usage(self.provider.protocol, reply)
        complete = {"input_tokens", "output_tokens"} <= tokens.keys()
        spent = cost(self.provider.prices, tokens) if complete else None
        self.spends.append(spent)
        choice = reply["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError(
                f"{attempt.path}: the reviewer stopped with {choice['finish_reason']!r}; reply ends with:\n"
                f"{(choice['message']['content'] or '')[-1500:]}"
            )
        result = json.loads(self.provider.redact(choice["message"]["content"]))
        criteria = self.review_criteria(attempt, result["criteria"])
        failure = self.failure_mode(attempt, result["failure_mode"])
        attempt.review = {
            "provider": self.provider.family,
            "model": self.provider.name,
            "rubric": self.revision,
            "criteria": criteria,
            "failure_mode": failure,
            "frames": [frame.record() for frame in frames],
            "cost_usd": spent,
        }
        write_json(attempt.path.with_name("review.json"), attempt.review)
        print(f"{attempt.path.parent}  {cost_label([spent])}", flush=True)

    def review_criteria(self, attempt: Attempt, response: dict):
        criteria = {}
        for entry in self.rubric["criteria"]:
            name = entry["name"]
            verdict, rationale = response[name]["verdict"], response[name]["rationale"]
            if verdict not in VERDICTS or not rationale.strip():
                raise ValueError(f"{attempt.path}: the reviewer returned an invalid verdict for {name}")
            criteria[name] = {"verdict": verdict, "rationale": rationale}
        return criteria

    def failure_mode(self, attempt: Attempt, failure: str | None):
        if attempt.success:
            if failure is not None:
                raise ValueError(f"{attempt.path}: a successful episode must have failure_mode null")
        else:
            name, _, rationale = failure.partition(": ") if failure else ("", "", "")
            if name not in self.rubric["failure_modes"] or not rationale.strip():
                raise ValueError(f"{attempt.path}: failure_mode lacks a valid category or reason")
        return failure


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "runs", type=Path, nargs="+", help="run directories, or directories that contain runs"
    )
    parser.add_argument("--review-provider", type=str.strip, required=True)
    parser.add_argument("--review-model", type=str.strip, required=True)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument(
        "--input-tokens", type=int, default=INPUT_TOKENS, help="conservative input token budget per episode"
    )
    args = parser.parse_args()
    if args.workers < 1 or args.input_tokens < 1:
        parser.error("workers and input tokens must be positive")
    if not args.review_provider or not args.review_model:
        parser.error("review provider and model must be nonempty")
    review_runs(
        args.runs,
        args.workers,
        args.input_tokens,
        provider_name=args.review_provider,
        model=args.review_model,
    )


def cost_label(amounts):
    if None in amounts:
        return "cost unavailable"
    return f"USD {sum(amounts):.6f}"


def review_runs(paths: list[Path], workers: int, input_tokens: int, *, provider_name, model, status=None):
    """Review valid episodes under paths that lack a review for this route and revision."""
    provider = Provider.load(provider_name, "review", model)
    reviewer = Reviewer(provider, input_tokens)
    roots = dict.fromkeys(Path(path).resolve() for path in paths)
    children = {path: run_directories(path) for path in roots}
    by_run = {run: attempts(run, reviewer) for run in sorted(set().union(*children.values()))}
    pending = [item for batch in by_run.values() for item in batch if item.valid and item.review is None]
    print(f"Reviewing {len(pending)} episodes", flush=True)
    try:
        if pending:
            with (
                httpx.Client(proxy=provider.proxy, trust_env=False, timeout=600) as client,
                ThreadPoolExecutor(max_workers=workers) as pool,
            ):
                for future in [pool.submit(reviewer.review, client, item) for item in pending]:
                    future.result()
    finally:
        known = sum(amount for amount in reviewer.spends if amount is not None)
        complete = len(reviewer.spends) == len(pending) and None not in reviewer.spends
        if status is not None:
            status.update(
                requested=len(pending),
                reviewed=sum(item.review is not None for item in pending),
                known_cost_usd=known,
                cost_usd=known if complete else None,
            )
        print(
            f"Review cost at configured prices: USD {known:.6f}"
            + ("" if complete else " (partial or unknown)"),
            flush=True,
        )

    batch = [item for items in by_run.values() for item in items]
    summaries = by_run | {
        root: [item for item in batch if item.run in runs] for root, runs in children.items()
    }
    for root, items in summaries.items():
        write_summary(root, items, reviewer)


def run_directories(root: Path) -> set[Path]:
    runs = set()
    for folder, names, files in os.walk(root):
        if "run.json" in files and "attempts" in names:
            runs.add(Path(folder))
            names.clear()
    if not runs:
        raise ValueError(f"{root} contains no run directory with run.json and attempts/")
    return runs


def stream_events(response: httpx.Response) -> list[dict]:
    events = []
    data = []
    for line in response.iter_lines():
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            payload = "\n".join(data)
            if payload == "[DONE]":
                break
            events.append(json.loads(payload))
            data.clear()
    return events


def attempts(run: Path, reviewer: Reviewer) -> list[Attempt]:
    model = json.loads((run / "run.json").read_bytes())["model"] or "unrecorded"
    items = []
    for path in sorted(run.glob("attempts/episode_*/recording_*/attempt.json")):
        item = Attempt(run, path, model, json.loads(path.read_bytes()))
        saved = path.with_name("review.json")
        if item.valid and saved.is_file():
            previous = json.loads(saved.read_bytes())
            if (
                previous.get("provider") == reviewer.provider.family
                and previous.get("model") == reviewer.provider.name
                and previous.get("rubric") == reviewer.revision
            ):
                item.review = previous
        items.append(item)
    if not items:
        raise ValueError(f"{run} has no archived episodes")
    return items


def write_summary(root: Path, items: list[Attempt], reviewer: Reviewer):
    reviewed = [item for item in items if item.valid]
    skipped = [item for item in items if not item.valid]
    current = [item for item in reviewed if item.selection is not None]
    names = [entry["name"] for entry in reviewer.rubric["criteria"]]
    lines = [
        "# Trajectory review summary",
        "",
        f"Reviewer `{reviewer.provider.family}/{reviewer.provider.name}`, revision `{reviewer.revision}`.",
        f"{len(items)} archived episodes: {len(reviewed)} reviewed ({len(reviewed) - len(current)} reused), "
        f"{len(skipped)} skipped with `reward_valid=false`.",
        f"Current call · {cost_label([item.review['cost_usd'] for item in current])}  ",
        f"All reviews at this revision · {cost_label([item.review['cost_usd'] for item in reviewed])}",
        "",
        "## Evaluated models",
        "",
        "| Model | Reviewed | Succeeded | " + " | ".join(f"{name} fail" for name in names) + " |",
        "| --- |" + " ---: |" * (len(names) + 2),
    ]
    for model in sorted({item.model for item in items}):
        group = [item for item in reviewed if item.model == model]
        stats = [len(group), sum(item.success for item in group)] + [
            sum(item.review["criteria"][name]["verdict"] == "fail" for item in group) for name in names
        ]
        lines.append(f"| {model} | " + " | ".join(map(str, stats)) + " |")
    if len({item.model for item in items}) == 1:
        lines.extend(["", "This batch has one evaluated model."])

    lines.extend(["", "## Failure modes", ""])
    failures = [item for item in reviewed if item.review["failure_mode"] is not None]
    modes = Counter(item.review["failure_mode"].partition(": ")[0] for item in failures)
    for mode, count in modes.most_common():
        lines.append(f"- {mode} ({count})")
    for item in failures:
        lines.append(f"- {attempt_link(root, item, 'review.json')} · {item.review['failure_mode']}")
    if not failures:
        lines.append("No valid failed episodes.")

    for name in names:
        counts = Counter(item.review["criteria"][name]["verdict"] for item in reviewed)
        lines.extend(
            ["", f"## {name}", "", ", ".join(f"{result} {counts[result]}" for result in VERDICTS), ""]
        )
        for item in reviewed:
            verdict = item.review["criteria"][name]
            if verdict["verdict"] == "fail":
                lines.append(
                    f"- {attempt_link(root, item, 'review.json')} · {verdict['verdict']} · "
                    f"{verdict['rationale']}"
                )

    lines.extend(["", "## Skipped invalid episodes", ""])
    for item in skipped:
        lines.append(f"- {attempt_link(root, item, 'attempt.json')} · `{item.metadata['error_type']}`")
    if not skipped:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Evidence sampling",
            "",
            f"Each episode gets {OVERVIEW_FRAMES} overview frames at evenly spaced simulation steps plus the "
            f"last frame of each wrist camera, and an input budget of {reviewer.input_tokens:,} conservative "
            f"tokens. Each image reserves {IMAGE_TOKENS:,} tokens and each UTF-8 byte of text counts as one. "
            "The system prompt, task, scoring and request envelope are reserved first. The transcript keeps "
            "readable messages, tool calls and results by ATIF step, keeps only captions for transcript "
            "images, and drops replayed and streamed copies. Over budget, it keeps the first and last "
            "entries, errors and non-robot tool calls, then fills the rest alternately from both ends and "
            "sends the kept entries in order. Reused reviews keep their original input.",
            "",
        ]
    )
    for item in current:
        selection = item.selection
        lines.append(
            f"- {attempt_link(root, item, 'review.json')} · kept {selection.kept}/{selection.total} entries"
        )
    durable_write(root / "review_summary.md", ("\n".join(lines) + "\n").encode())


def attempt_link(root: Path, attempt: Attempt, filename: str) -> str:
    target = attempt.path.with_name(filename)
    context = os.path.relpath(attempt.run, root)
    label = f"{context}/{target.parent.parent.name}/{target.parent.name}"
    return f"[`{label.removeprefix('./')}`]({quote(os.path.relpath(target, root))})"


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def select(entries: list[Evidence], budget: int) -> Selection:
    """Keep endpoints and error evidence, then fill the budget from both ends."""
    keep = ({0, len(entries) - 1} if entries else set()) | {
        i for i, entry in enumerate(entries) if entry.required
    }
    sizes = [len(entry.text.encode()) + 1 for entry in entries]
    remaining = budget - sum(sizes[i] for i in keep)
    if remaining < 0:
        raise ValueError(
            f"endpoint, error and boundary evidence needs {budget - remaining} conservative tokens, "
            f"but the transcript budget is {budget}"
        )
    undecided = [i for i in range(len(entries)) if i not in keep]
    mid = (len(undecided) + 1) // 2
    for ends in zip_longest(undecided[:mid], reversed(undecided[mid:])):
        for i in ends:
            if i is not None and sizes[i] <= remaining:
                keep.add(i)
                remaining -= sizes[i]
    return Selection("".join(entries[i].text + "\n" for i in sorted(keep)), len(keep), len(entries))


def robot_packet(content):
    return json.loads(content if isinstance(content, str) else content[0]["text"])


def replayed_robot_reply(content, recorded):
    if isinstance(content, list) and len(content) == 1:
        content = content[0]
    if isinstance(content, dict):
        content = content.get("text")
    if not isinstance(content, str) or not content.lstrip().startswith("{"):
        return False
    try:
        packet, end = JSON_DECODER.raw_decode(content.lstrip())
    except json.JSONDecodeError:
        return False
    remainder = content.lstrip()[end:].strip()
    return (not remainder or remainder.startswith("<system-reminder>")) and packet == recorded


def without_images(value):
    if isinstance(value, dict):
        if value.get("type") in IMAGE_TYPES or value.get("encoding") == "base64":
            return {"note": "archived image or binary attachment omitted"}
        return {key: without_images(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_images(item) for item in value]
    return IMAGE_URL.sub("[image content omitted]", value) if isinstance(value, str) else value


def result_errors(value):
    if isinstance(value, dict):
        if (
            value.get("ok") is False
            or value.get("reachable") is False
            or value.get("isError")
            or value.get("error")
            or value.get("failure_category")
        ):
            yield {
                field: value[field]
                for field in (
                    "error",
                    "reason",
                    "failure_category",
                    "target",
                    "status",
                    "content",
                    "reachable",
                )
                if field in value
            }
        for item in value.values():
            yield from result_errors(item)
    elif isinstance(value, list):
        for item in value:
            yield from result_errors(item)


def result_text_has_error(content):
    if isinstance(content, str):
        return bool(TOOL_ERROR.search(content))
    if isinstance(content, list):
        return any(result_text_has_error(part) for part in content)
    if isinstance(content, dict):
        return bool(content.get("is_error") or result_text_has_error(content.get("text")))
    return False


def sample_frames(attempt: Path, metadata: dict) -> list[Frame]:
    """Take OVERVIEW_FRAMES overview frames at evenly spaced steps and the last frame of other cameras."""
    video = metadata["video"]
    steps = video["frame_indices"]
    hz = metadata["evaluation"]["control_hz"]
    targets = [round(index * steps[-1] / (OVERVIEW_FRAMES - 1)) for index in range(OVERVIEW_FRAMES)]
    overview = sorted({nearest_frame(steps, target) for target in targets})
    frames = []
    for key, relative in video["paths"].items():
        wanted = overview if key == OVERVIEW_CAMERA else [len(steps) - 1]
        camera = key.removeprefix("observation.images.")
        for index, jpeg in decode_frames(attempt / relative, wanted):
            frames.append(Frame(camera, index, steps[index], steps[index] / hz, jpeg))
    return frames


def nearest_frame(steps: list[int], target: int) -> int:
    position = bisect_left(steps, target)
    candidates = [index for index in (position - 1, position) if 0 <= index < len(steps)]
    return min(candidates, key=lambda index: (abs(steps[index] - target), index))


def decode_frames(path: Path, indices: list[int]) -> list[tuple[int, bytes]]:
    wanted = set(indices)
    images = []
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(container.streams.video[0])):
            if index in wanted:
                buffer = io.BytesIO()
                frame.to_image().save(buffer, "JPEG", quality=JPEG_QUALITY)
                images.append((index, buffer.getvalue()))
                if len(images) == len(wanted):
                    break
    if len(images) != len(wanted):
        raise ValueError(f"{path} decoded only {len(images)}/{len(wanted)} of the requested frames")
    return images


if __name__ == "__main__":
    main()
