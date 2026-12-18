"""Frame-indexed camera video encoding shared by Studio and evaluation."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np

REPLAY_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


class ObservationVideo:
    """Encode camera samples at their capture times."""

    def __init__(self, path: Path, control_dt: float, *, crf: int = 18) -> None:
        self._time_base = Fraction(control_dt).limit_denominator(1_000_000)
        self._path = path
        self._pending_path = path.with_suffix(".recording.mp4")
        self._container = av.open(
            str(self._pending_path),
            "w",
            options={"movflags": "empty_moov+default_base_moof+frag_every_frame", "flush_packets": "1"},
        )
        self._stream = self._container.add_stream("libx264", rate=1 / self._time_base)
        self._muxed = 0
        self._published = False
        self._stream.pix_fmt = "yuv420p"
        self._stream.thread_count = 1
        self._stream.codec_context.time_base = self._time_base
        self._stream.codec_context.max_b_frames = 0
        self._stream.options = {"crf": str(crf), "tune": "zerolatency"}
        self._frame: av.VideoFrame | None = None
        self._durations: dict[int, int] = {}

    def append(self, image: np.ndarray, frame_index: int) -> None:
        """Append one RGB image; each stored frame plays exactly once."""
        if self._frame is None:
            self._stream.height, self._stream.width = image.shape[:2]
            self._publish_initial(image)
        else:
            self._encode(frame_index)
        self._frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        self._frame.pts = frame_index
        self._frame.time_base = self._time_base

    def _encode(self, end_frame: int) -> None:
        self._durations[self._frame.pts] = end_frame - self._frame.pts
        self._mux(self._stream.encode(self._frame))

    def _mux(self, packets) -> None:
        for packet in packets:
            # x264 does not propagate VideoFrame.duration to its encoded packets.
            packet.duration = self._durations.pop(packet.pts)
            self._container.mux(packet)
            self._muxed += 1
            # The MP4 muxer commits a fragment when it sees the following packet.
            if self._muxed >= 2:
                self._publish_fragments()

    def _publish_initial(self, image: np.ndarray) -> None:
        """Keep a playable first image until the first complete fragment is written."""
        temporary = self._path.with_suffix(".initial.mp4")
        with av.open(str(temporary), "w") as container:
            stream = container.add_stream("libx264", rate=1 / self._time_base)
            stream.height, stream.width = image.shape[:2]
            stream.pix_fmt = "yuv420p"
            stream.thread_count = 1
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        temporary.replace(self._path)

    def _publish_fragments(self) -> None:
        if not self._published:
            self._pending_path.replace(self._path)
            self._published = True

    def close(self, end_frame: int) -> None:
        """Keep the terminal image visible for at least one control interval."""
        try:
            if self._frame is not None:
                self._encode(max(end_frame, self._frame.pts + 1))
            if self._stream.codec_context.is_open:
                self._mux(self._stream.encode())
        finally:
            self._container.close()
        if self._muxed:
            self._publish_fragments()


def camera_strip(images: tuple[np.ndarray, ...]) -> np.ndarray:
    """Place full RGB camera views in one horizontal row, padding shorter views."""
    height = max(image.shape[0] for image in images)
    return np.concatenate(
        [
            image
            if image.shape[0] == height
            else np.pad(image, ((0, height - image.shape[0]), (0, 0), (0, 0)))
            for image in images
        ],
        axis=1,
    )
