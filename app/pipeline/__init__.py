r"""LectureLens multimodal processing pipeline (proposal Figure 2).

    video --> media (FFmpeg: 16 kHz mono wav, 15 s chunks) --> asr  ----------------\
          \-> keyframes (OpenCV board reconstruction) --> ocr --> visual cues ------+--> align --> fuse --> summarize
                                                                                    (E1 / E2 / E3)     (incremental windows)

Each model stage has interchangeable backends (see app/config.py). Heavy libraries are imported lazily,
so the web app starts even when they are not installed; the job log then says what is missing.
"""


class PipelineError(Exception):
    """A stage failed. The message is safe to show to the user."""


class Cancelled(Exception):
    """The user cancelled the job."""
