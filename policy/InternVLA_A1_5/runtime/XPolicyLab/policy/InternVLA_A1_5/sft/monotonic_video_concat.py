"""Stream-copy v2.1 videos while preserving v3 episode presentation times.

Some dual_yam leaves mix H.264 Baseline and B-frame encoders. FFmpeg's concat
demuxer preserves their presentation times but may emit a backward DTS at a
segment boundary; the stock PyAV muxer rejects that packet. Reassigning a
single decode-order timeline leaves every packet's PTS and bitstream intact.
"""

from __future__ import annotations

import tempfile
from fractions import Fraction
from pathlib import Path

import av


def concatenate_video_files_monotonic(
    input_video_paths: list[Path | str], output_video_path: Path, overwrite: bool = True,
) -> None:
    output = Path(output_video_path)
    if output.exists() and not overwrite:
        return
    paths = [Path(path).resolve(strict=True) for path in input_video_paths]
    if not paths:
        raise FileNotFoundError("no input videos to concatenate")
    if any("'" in str(path) or "\n" in str(path) for path in paths):
        raise ValueError("ffconcat input paths cannot contain quotes or newlines")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ffconcat", delete=False) as listing:
        listing.write("ffconcat version 1.0\n")
        for path in paths:
            listing.write(f"file '{path}'\n")
        listing_path = Path(listing.name)
    temporary_output = None
    try:
        with av.open(str(listing_path), format="concat", options={"safe": "0"}) as source:
            if len(source.streams) != 1 or source.streams[0].type != "video":
                raise ValueError("dual_yam v3 concat expects exactly one video stream")
            stream = source.streams.video[0]
            if stream.average_rate is None or stream.time_base is None:
                raise ValueError("video frame rate or time base is missing")
            time_base = stream.time_base
            step_fraction = (Fraction(1, 1) / stream.average_rate) / time_base
            if step_fraction.denominator != 1:
                raise ValueError(f"nonintegral video frame step: {step_fraction}")
            frame_step = int(step_fraction)
            if frame_step < 1:
                raise ValueError("video frame step must be positive")
            packet_count = 0
            decode_delay = 0
            for packet in source.demux(stream):
                if packet.dts is None:
                    continue
                if packet.pts is None or packet.duration not in (None, frame_step):
                    raise ValueError("dual_yam video has missing PTS or variable packet duration")
                decode_delay = max(decode_delay, packet_count * frame_step - packet.pts)
                packet_count += 1
        if packet_count < 1:
            raise ValueError("video concat has no packets")

        expected_frames = 0
        for path in paths:
            with av.open(str(path)) as source:
                if len(source.streams) != 1 or source.streams[0].type != "video":
                    raise ValueError(f"unexpected stream layout: {path}")
                stream = source.streams.video[0]
                if stream.time_base != time_base or stream.average_rate != Fraction(1, 1) / (frame_step * time_base):
                    raise ValueError(f"mixed video time base or frame rate: {path}")
                if stream.duration is None or stream.duration % frame_step:
                    raise ValueError(f"nonintegral source duration: {path}")
                expected_frames += stream.duration // frame_step
        if packet_count != expected_frames:
            raise ValueError(f"concat packets {packet_count} != source frames {expected_frames}")

        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=output.parent, delete=False) as staged:
            temporary_output = Path(staged.name)
        with av.open(str(listing_path), format="concat", options={"safe": "0"}) as source:
            source_stream = source.streams.video[0]
            with av.open(str(temporary_output), mode="w", options={"movflags": "faststart"}) as target:
                target_stream = target.add_stream_from_template(source_stream, opaque=True)
                target_stream.time_base = time_base
                written = 0
                for packet in source.demux(source_stream):
                    if packet.dts is None:
                        continue
                    packet.dts = written * frame_step - decode_delay
                    packet.stream = target_stream
                    target.mux(packet)
                    written += 1
        if written != packet_count:
            raise ValueError(f"written packets {written} != scanned packets {packet_count}")
        with av.open(str(temporary_output)) as result:
            stream = result.streams.video[0]
            if stream.frames != packet_count or stream.duration != packet_count * frame_step:
                raise ValueError("concatenated video frame count or duration changed")
        temporary_output.replace(output)
    finally:
        listing_path.unlink(missing_ok=True)
        if temporary_output is not None:
            temporary_output.unlink(missing_ok=True)
