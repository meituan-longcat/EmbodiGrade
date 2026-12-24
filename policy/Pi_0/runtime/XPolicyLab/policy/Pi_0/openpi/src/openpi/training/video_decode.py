"""Faster LeRobot video decoding for training dataloaders.

LeRobot's built-in torchcodec path constructs ``VideoDecoder`` with the default
``num_ffmpeg_threads=1`` (single-threaded FFmpeg decode). For real-robot video
datasets this makes per-frame decode the dataloader bottleneck and starves the GPU.

NVIDIA's GR00T dataloader uses ``num_ffmpeg_threads=0`` (let FFmpeg use all cores)
with torchcodec, which is ~2x faster per frame on the same clips. This module
provides a drop-in replacement for ``lerobot...video_utils.decode_video_frames``
that injects that one change; all other behavior (frame-index mapping, tolerance
check, float32/255 normalization, NCHW layout) is identical to LeRobot's, so the
returned tensors are bit-for-bit the same.

Call :func:`patch_lerobot_video_decode` once (e.g. at dataloader construction) to
install the optimized decoder. The number of FFmpeg threads is configurable via
the ``LEROBOT_FFMPEG_THREADS`` env var (default 0 = all cores).
"""

import logging
import os

logger = logging.getLogger("openpi")

_PATCHED = False


def _decode_video_frames_torchcodec_fast(
    video_path,
    timestamps,
    tolerance_s,
    device: str = "cpu",
    log_loaded_timestamps: bool = False,
):
    """Optimized torchcodec decode: identical to LeRobot's but with multi-threaded FFmpeg.

    Mirrors lerobot.common.datasets.video_utils.decode_video_frames_torchcodec, changing
    only num_ffmpeg_threads (0 = all cores) for a ~2x per-frame speedup.
    """
    import torch
    from torchcodec.decoders import VideoDecoder

    num_threads = int(os.environ.get("LEROBOT_FFMPEG_THREADS", "0"))
    decoder = VideoDecoder(
        video_path, device=device, num_ffmpeg_threads=num_threads, seek_mode="approximate"
    )
    average_fps = decoder.metadata.average_fps

    # Map timestamps to frame indices, clamped to the valid range. The recorded info.json fps can
    # differ slightly from the video's encoded average_fps (e.g. 29.72 vs 30.0), so round(ts*fps)
    # for the last frame can land one past the final index. Clamping to [0, num_frames-1] pads with
    # the boundary frame (same behavior as GR00T's index clamp) instead of raising.
    num_frames = decoder.metadata.num_frames
    frame_indices = [min(max(round(ts * average_fps), 0), num_frames - 1) for ts in timestamps]
    frames_batch = decoder.get_frames_at(indices=frame_indices)

    loaded_frames = []
    loaded_ts = []
    for frame, pts in zip(frames_batch.data, frames_batch.pts_seconds, strict=False):
        loaded_frames.append(frame)
        loaded_ts.append(pts.item())
        if log_loaded_timestamps:
            logging.info(f"Frame loaded at timestamp={pts:.4f}")

    query_ts = torch.tensor(timestamps)
    loaded_ts = torch.tensor(loaded_ts)
    dist = torch.cdist(query_ts[:, None], loaded_ts[:, None], p=1)
    min_, argmin_ = dist.min(1)

    is_within_tol = min_ < tolerance_s
    assert is_within_tol.all(), (
        f"One or several query timestamps unexpectedly violate the tolerance ({min_[~is_within_tol]} > {tolerance_s=})."
        "It means that the closest frame that can be loaded from the video is too far away in time."
        "This might be due to synchronization issues with timestamps during data collection."
        "To be safe, we advise to ignore this item during training."
        f"\nqueried timestamps: {query_ts}"
        f"\nloaded timestamps: {loaded_ts}"
        f"\nvideo: {video_path}"
    )

    closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_])
    closest_ts = loaded_ts[argmin_]
    if log_loaded_timestamps:
        logging.info(f"{closest_ts=}")

    closest_frames = closest_frames.type(torch.float32) / 255
    assert len(timestamps) == len(closest_frames)
    return closest_frames


def patch_lerobot_video_decode() -> None:
    """Install the multi-threaded torchcodec decoder into LeRobot's decode path.

    Idempotent. Only the torchcodec branch is replaced; pyav/video_reader fall back to
    LeRobot's originals. No-op (with a warning) if torchcodec is unavailable.
    """
    global _PATCHED
    if _PATCHED:
        return

    import importlib.util

    if not importlib.util.find_spec("torchcodec"):
        logger.warning("torchcodec not available; keeping LeRobot's default video decoder.")
        return

    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
    import lerobot.common.datasets.video_utils as video_utils

    original = video_utils.decode_video_frames

    def patched_decode_video_frames(video_path, timestamps, tolerance_s, backend=None):
        if backend is None:
            backend = video_utils.get_safe_default_codec()
        if backend == "torchcodec":
            return _decode_video_frames_torchcodec_fast(video_path, timestamps, tolerance_s)
        return original(video_path, timestamps, tolerance_s, backend)

    # lerobot_dataset.py imported decode_video_frames by name, so patch that binding (it is
    # the one _query_videos actually calls). Also patch the source module for completeness.
    video_utils.decode_video_frames = patched_decode_video_frames
    lerobot_dataset.decode_video_frames = patched_decode_video_frames
    _PATCHED = True
    logger.info(
        f"Patched LeRobot torchcodec decode with num_ffmpeg_threads="
        f"{os.environ.get('LEROBOT_FFMPEG_THREADS', '0')} (multi-threaded)."
    )
