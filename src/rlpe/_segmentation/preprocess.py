"""OpenCV preprocessing and watershed helpers used by PanelSegmenter."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_gray(image: np.ndarray) -> np.ndarray:
    """Shared grayscale+blur+threshold preprocessing.

    Two paths are produced and the caller picks the better one:
      - ``th_otsu``   : plain Otsu (fast; works for sparse plates like pl01)
      - ``th_enhanced``: morphological open→close→erode + adaptive threshold
                         (handles dense plates like pl04 where specimens
                         touch, scale bars merge into the blob, and the
                         background has SEM metadata text strips)
    ``_segment_with_opencv`` runs both and merges the results so that
    dense plates aren't silently under-segmented.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(th_otsu) > th_otsu.size // 2:
        th_otsu = cv2.bitwise_not(th_otsu)
    return th_otsu


def preprocess_enhanced(gray: np.ndarray) -> np.ndarray:
    """Morphological pipeline for dense plates with touching specimens.

    Steps (LLM-suggested):
      1. Morphological OPEN with 5x5 rect → removes scale bars / labels
      2. Morphological CLOSE with 7x7 ellipse → fills lattice pores
         (reduced from 9x9: the larger kernel merged entire rows of
         hollis2006 pl03 into single CCs, dropping 3 panels per plate)
      3. 3x3 erode → breaks spine-to-spine bridges between specimens
      4. Adaptive Gaussian threshold (block=51, C=5) → handles the
         non-uniform background that defeats global Otsu
    """
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    img_open = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_open)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    img_closed = cv2.morphologyEx(img_open, cv2.MORPH_CLOSE, kernel_close)
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    img_eroded = cv2.erode(img_closed, kernel_erode, iterations=1)
    binary = cv2.adaptiveThreshold(
        img_eroded,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        51,
        5,
    )
    return binary


def watershed_split_cc(
    gray: np.ndarray,
    binary: np.ndarray,
    cc_bbox: tuple[int, int, int, int],
    min_seed_area: int,
) -> list[tuple[int, int, int, int]]:
    """Split a single connected component via the watershed algorithm.

    Phase A.2 implementation: when the Otsu/enhanced branches return
    a CC that is large enough to be a merged-blob candidate (e.g. 2
    touching specimens that the morphology didn't break apart), the
    watershed algorithm can split it into sub-regions.

    Algorithm (4 steps, all standard watershed):
      1. Crop the binary mask to the CC's bounding box and zero the
         background.
      2. Compute the distance transform of the (cropped) binary
         mask. Local maxima of the distance transform are the
         "centers" of the constituent specimens.
      3. Find the seeds: dilate the distance transform with a 3x3
         kernel so neighbouring maxima collapse to a single point,
         threshold at 0.7 * max, then run connected components.
         Each CC of the thresholded map is a seed.
      4. Apply cv2.watershed with the seed markers (label 1 = first
         seed, label 2 = second seed, etc.). The watershed
         boundaries are marked with -1; positive labels are the
         sub-regions. The label-0 background (i.e. the area outside
         the original CC) is masked out before returning bboxes.

    Returns a list of (x, y, w, h) bboxes in the **original image's
    coordinate system** (not the cropped one — the caller wants
    global coordinates).
    """
    x0, y0, w, h = cc_bbox
    # Crop the binary mask to the CC's bounding box.
    crop_bin = binary[y0 : y0 + h, x0 : x0 + w]
    if crop_bin.size == 0 or not np.any(crop_bin):
        return []
    # A caller's bbox can include neighbouring background components.
    # Watershed must only grow through the target (largest) CC; otherwise
    # a small nearby speck is treated as unknown foreground and assigned
    # to the nearest specimen seed.
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(crop_bin, connectivity=8)
    if n_cc <= 1:
        return []
    largest_label = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
    crop_bin = np.where(cc_labels == largest_label, crop_bin, 0).astype(np.uint8)
    # Crop the grayscale image too — cv2.watershed needs a 3-channel
    # 8-bit image (the standard recipe is to convert grayscale to BGR).
    crop_gray = gray[y0 : y0 + h, x0 : x0 + w]
    if crop_gray.ndim == 2:
        crop_bgr = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)
    else:
        crop_bgr = crop_gray

    # Distance transform. The "DIST_L2" mask gives Euclidean
    # distance to the nearest zero pixel; we use the binary CC
    # as the foreground mask.
    dist = cv2.distanceTransform(crop_bin, cv2.DIST_L2, 5)
    # Local-maxima detection. We use a "ridge-extraction"
    # approach: threshold the distance transform at 70% of its
    # max value to get the "high-ridge" region, then connected
    # components that ridge region to find seeds. A single
    # dist==dilate(dist) local-max test only gives 1-pixel peaks
    # because the dist values are smoothly varying; ridge
    # extraction gives a region of ~10-30 pixels per seed.
    dmax = float(dist.max())
    if dmax <= 0:
        return []
    ridge_mask = (dist > 0.7 * dmax).astype(np.uint8) * 255
    n_ridges, ridge_labels, ridge_stats, _ = cv2.connectedComponentsWithStats(
        ridge_mask,
        connectivity=8,
    )
    if n_ridges <= 1:
        return []  # no real split possible (only 1 ridge = same as 1 blob)
    # Use each ridge CC as a seed. Place the seed marker value
    # (ridge_idx + 1) at the ridge's pixels. CV2.watershed
    # convention:
    #   marker == 0  → unknown (watershed will assign to nearest seed)
    #   marker == 1  → seed 1
    #   marker == 2  → seed 2 (each unique positive value is one seed)
    # The watershed then EXPANDS each seed into the surrounding
    # unknown (marker == 0) region, drawing boundaries (marker == -1)
    # where two seeds meet.
    n_seeds = n_ridges
    seed_labels = ridge_labels
    seed_stats = ridge_stats
    peak_mask = ridge_mask > 0
    # Build a markers image: 0 for unknown (watershed to decide),
    # unique positive value per seed. Background pixels (crop_bin
    # == 0) and unknown foreground (not yet covered by a seed)
    # both start at 0.
    markers = np.zeros(crop_bin.shape, dtype=np.int32)
    # Watershed treats marker 0 as unknown and would grow the nearest
    # seed into background pixels. Pin all out-of-component pixels to
    # the watershed boundary label before inference.
    markers[crop_bin == 0] = -1
    # P1-4 fix: use a separate marker counter so that skipping small
    # seeds (continue) does NOT create gaps in marker values.
    # Previously seed_idx+1 drifted from seed_stats[seed_idx] when
    # seeds were skipped, causing wrong boundary assignments in
    # cv2.watershed and missing sub-regions in the post-watershed loop.
    marker_val = 1
    for seed_idx in range(1, n_seeds):
        sx, sy, sw, sh, sa = seed_stats[seed_idx]
        if sa < min_seed_area:
            # Tiny seed: skip — the watershed boundary will eat
            # most of it and we'll over-segment.
            continue
        marker_val += 1
        # Place this seed's marker value at the ridge's pixels.
        markers[seed_labels == seed_idx] = marker_val
    # Apply watershed.
    cv2.watershed(crop_bgr, markers)
    # Collect sub-region bboxes from the post-watershed labels.
    sub_bboxes: list[tuple[int, int, int, int]] = []
    # P1-4 fix: max label is marker_val (not n_seeds), because skipped
    # seeds leave gaps and the watershed output only contains marker_val
    # labels that were actually placed.
    for label in range(2, marker_val + 1):
        sub_mask = markers == label
        if not sub_mask.any():
            continue
        ys, xs = np.where(sub_mask)
        if len(xs) == 0:
            continue
        sx0, sx1 = int(xs.min()), int(xs.max() + 1)
        sy0, sy1 = int(ys.min()), int(ys.max() + 1)
        sub_bboxes.append((sx0 + x0, sy0 + y0, sx1 - sx0, sy1 - sy0))
    return sub_bboxes
