from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Task 4.1 (2026-12-19): bounded image-decode cache.
#
# ``imread_unicode`` is called repeatedly for the same plate / panel
# paths (page discovery, panel read-back, caption OCR). Each call used
# to re-read the whole file with ``np.fromfile`` and re-run
# ``cv2.imdecode``; on a 200-page paper that decodes the same plate
# dozens of times. The cache below keeps the decoded arrays keyed by
# ``(str(path), st_mtime_ns, st_size, flags)`` — so a rewritten file
# (new mtime or size) is a natural miss — and evicts the oldest entries
# once the retained bytes exceed ``limit_bytes``. The cap matches
# ``PipelineConfig.image_decode_cache_mb`` (default 256 MB); ``0``
# disables caching. Retune at runtime with ``set_decode_cache_limit_mb``.
_DEFAULT_DECODE_CACHE_MB = 256
_MISS = object()


class _BoundedDecodeCache:
    """Thread-safe LRU cache of decoded image arrays.

    Entries are keyed by ``(str(path), st_mtime_ns, st_size, flags)`` so
    a modified file is a cache miss, and the least-recently-used entries
    are evicted once the retained bytes exceed ``limit_bytes``. A decode
    that yields ``None`` (``cv2.imdecode`` could not decode the bytes) is
    cached too, so a corrupt file is not re-decoded on every call. All
    dict access is guarded by a lock so the pipeline's thread pool can
    share one cache safely.
    """

    def __init__(self, limit_mb: int = _DEFAULT_DECODE_CACHE_MB) -> None:
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[Any, ...], np.ndarray | None] = OrderedDict()
        self._bytes = 0
        self.limit_bytes = max(0, int(limit_mb)) * 1024 * 1024

    def clear(self) -> None:
        """Drop every cached entry (tests, and on a limit retune)."""
        with self._lock:
            self._store.clear()
            self._bytes = 0

    def get(self, key: tuple[Any, ...]) -> Any:
        """Return the cached value for ``key``, or ``_MISS`` when absent."""
        with self._lock:
            if key not in self._store:
                return _MISS
            self._store.move_to_end(key)
            return self._store[key]

    def put(self, key: tuple[Any, ...], value: np.ndarray | None) -> None:
        """Insert ``value`` under ``key``, evicting the oldest entries."""
        nbytes = 0 if value is None else int(value.nbytes)
        with self._lock:
            limit_bytes = self.limit_bytes
            if limit_bytes <= 0 or nbytes > limit_bytes:
                return
            previous = self._store.pop(key, _MISS)
            if previous is not _MISS:
                self._bytes -= 0 if previous is None else int(previous.nbytes)
            self._store[key] = value
            self._bytes += nbytes
            while self._bytes > limit_bytes and self._store:
                _, evicted = self._store.popitem(last=False)
                self._bytes -= 0 if evicted is None else int(evicted.nbytes)

    def set_limit_bytes(self, limit_bytes: int) -> None:
        """Atomically retune the byte cap, evicting entries or clearing at 0."""
        with self._lock:
            self.limit_bytes = max(0, int(limit_bytes))
            if self.limit_bytes <= 0:
                self._store.clear()
                self._bytes = 0
                return
            while self._bytes > self.limit_bytes and self._store:
                _, evicted = self._store.popitem(last=False)
                self._bytes -= 0 if evicted is None else int(evicted.nbytes)


_DECODE_CACHE = _BoundedDecodeCache()


def set_decode_cache_limit_mb(limit_mb: int) -> None:
    """Retune the decode-cache cap (``0`` disables caching and clears it).

    The store is process-global: concurrent pipelines share one cache and
    the most recent call wins. The update itself is lock-protected.
    """
    _DECODE_CACHE.set_limit_bytes(max(0, int(limit_mb)) * 1024 * 1024)


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Unicode-safe :func:`cv2.imread`.

    2026-09-14 (Ark 12s-failure root cause): ``cv2.imread`` on Windows
    opens the file with the ANSI locale codec, so any non-ASCII path
    component (Chinese output directories, ``C:\\Users\\<中文名>\\``, …)
    silently returns ``None`` — every plate image became "unreadable"
    and whole papers collapsed to 0 rows. ``np.fromfile`` goes through
    Python's own file API, so round-tripping the bytes through
    ``cv2.imdecode`` reads any path OpenCV itself cannot.

    Results are memoised in :data:`_DECODE_CACHE`, keyed by
    ``(str(path), st_mtime_ns, st_size, flags)``, so repeated reads of
    the same unchanged file return the identical array instead of
    re-decoding; a rewritten file (new mtime or size) is a miss.
    """
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size, int(flags))
    cached = _DECODE_CACHE.get(key)
    if cached is not _MISS:
        return cached
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    image = cv2.imdecode(data, flags)
    _DECODE_CACHE.put(key, image)
    return image


def imwrite_unicode(path: str | Path, image: np.ndarray, params: list[int] | None = None) -> bool:
    """Unicode-safe :func:`cv2.imwrite` (same Windows ANSI-path issue as
    :func:`imread_unicode`; ``cv2.imwrite`` silently fails for non-ASCII
    paths). Returns True when the encoded bytes were written.

    ``params`` is cv2's imwrite parameter list, e.g.
    ``[cv2.IMWRITE_PNG_COMPRESSION, 3]``.
    """
    path = Path(path)
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, image, params or [])
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True


def load_image(image_path: str | Path) -> np.ndarray | None:
    return imread_unicode(image_path)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def denoise(image: np.ndarray) -> np.ndarray:
    gray = enhance_contrast(image)
    return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)


def binarize(image: np.ndarray) -> np.ndarray:
    gray = denoise(image)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def resize_keep_ratio(image: np.ndarray, max_side: int = 2000) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return image
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def preprocess_for_ocr(image_path: str | Path) -> np.ndarray | None:
    image = load_image(image_path)
    if image is None:
        return None
    image = resize_keep_ratio(image)
    return binarize(image)


def crop_image(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    return image[y : y + h, x : x + w]
