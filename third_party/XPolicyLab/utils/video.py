"""Video encoding for datasets with bounded random-frame decoding cost."""

from pathlib import Path

VIDEO_GOP_SIZE = 30


def reencode_video_gop30(source: Path, destination: Path) -> None:
    """Losslessly reencode a video without changing its pixels or timestamps."""
    import av

    with av.open(str(source)) as reader, destination.open("xb") as output:
        source_stream = reader.streams.video[0]
        source_stream.thread_count = 2
        with av.open(output, "w", format="mp4") as writer:
            stream = writer.add_stream("libx264", rate=source_stream.average_rate)
            stream.width = source_stream.width
            stream.height = source_stream.height
            stream.pix_fmt = source_stream.codec_context.format.name
            stream.time_base = source_stream.time_base
            stream.codec_context.thread_count = 2
            stream.codec_context.gop_size = VIDEO_GOP_SIZE
            stream.codec_context.color_range = source_stream.codec_context.color_range
            stream.codec_context.colorspace = source_stream.codec_context.colorspace
            stream.codec_context.color_primaries = source_stream.codec_context.color_primaries
            stream.codec_context.color_trc = source_stream.codec_context.color_trc
            stream.options = {"crf": "0", "preset": "fast", "keyint_min": str(VIDEO_GOP_SIZE), "sc_threshold": "0"}
            for frame in reader.decode(source_stream):
                frame.pict_type = av.video.frame.PictureType.NONE
                for packet in stream.encode(frame):
                    writer.mux(packet)
            for packet in stream.encode():
                writer.mux(packet)
