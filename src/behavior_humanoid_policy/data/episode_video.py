"""Decode one camera's MP4 in presentation order. Frame k corresponds to row k."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def video_frame_count(path) -> int | None:
    """Exact frame count of an mp4, from the container index, without decoding.

    None when it cannot be established: PyAV missing, file unreadable, or a fragmented
    mp4 (no sample-size table, reports 0). None means "unknown", never "empty".
    """
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(path)) as container:
            streams = container.streams.video
            if not streams:
                return None
            n = int(streams[0].frames)
    except Exception:
        return None
    return n or None


class EpisodeImages:
    """Read RGB frames in order, seeking to a keyframe for backward jumps."""

    def __init__(self, video: str | Path, *, n_rows: int) -> None:
        self.path = Path(video)
        if not self.path.is_file():
            raise FileNotFoundError(f"no video at {self.path}")
        if self.path.suffix.lower() != ".mp4":
            raise ValueError(f"expected an MP4 file, got {self.path}")
        self.n_rows = int(n_rows)
        probed = video_frame_count(self.path)
        if probed is not None and probed != self.n_rows:
            raise ValueError(
                f"{self.path} holds {probed} video frames but the episode "
                f"has {self.n_rows} rows; frame k must be row k"
            )

        self._container = None
        self._stream = None
        self._decoder = None
        self._next_index = 0

    def __len__(self) -> int:
        return self.n_rows

    def __enter__(self) -> "EpisodeImages":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()

    def close(self) -> None:
        container, self._container = self._container, None
        self._stream = None
        self._decoder = None
        if container is not None:
            try:
                container.close()
            except Exception:
                pass

    def frame(self, i: int) -> np.ndarray:
        """Return row i as an HxWx3 uint8 RGB array."""
        if not 0 <= i < self.n_rows:
            raise IndexError(i)
        if self._decoder is None or i < self._next_index:
            self._ensure_decoder(i)
        for decoded in self._decoder:
            at = self._advance(decoded)
            if at == i:
                return decoded.to_ndarray(format="rgb24")
            if at > i:
                # Seek landed past the target (or pts are non-monotonic). Rewind and
                # walk forward; cannot loop, since from frame 0 overshoot is impossible.
                self._ensure_decoder(0)
                for again in self._decoder:
                    if self._advance(again) == i:
                        return again.to_ndarray(format="rgb24")
                break
        raise ValueError(f"{self.path}: could not decode frame {i}")

    def iter_frames(self, start: int = 0, step: int = 1):
        """Yield (row, RGB array) pairs, converting only the requested frames."""
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        self._ensure_decoder(start)
        for decoded in self._decoder:
            i = self._advance(decoded)
            if i >= self.n_rows:
                break
            if i < start or (i - start) % step:
                continue
            yield i, decoded.to_ndarray(format="rgb24")

    def _ensure_decoder(self, target: int) -> None:
        """Open (or re-seek) the decoder so it is positioned at or before ``target``."""
        import av

        if self._container is None:
            self._container = av.open(str(self.path))
            self._stream = self._container.streams.video[0]
            self._stream.thread_type = "AUTO"

        if target > 0:
            rate = self._stream.average_rate
            time_base = self._stream.time_base
            if rate and time_base:
                pts = int(round(float(target) / float(rate) / float(time_base)))
                self._container.seek(pts, stream=self._stream, backward=True)
            else:
                self._container.seek(0, stream=self._stream, backward=True)
        else:
            self._container.seek(0, stream=self._stream, backward=True)

        self._decoder = self._container.decode(video=0)
        self._next_index = 0 if target == 0 else -1  # -1 = "unknown, derive from pts"

    def _advance(self, decoded) -> int:
        """Index of a just-decoded frame, from its pts.

        A keyframe seek resumes the decoder at some earlier frame, so a plain counter
        would be wrong; pts is authoritative. The counter only covers streams without it.
        """
        index = None
        if decoded.pts is not None:
            rate = self._stream.average_rate
            time_base = self._stream.time_base
            if rate and time_base:
                index = int(round(float(decoded.pts * time_base) * float(rate)))
        if index is None:
            index = max(self._next_index, 0)
        self._next_index = index + 1
        return index
