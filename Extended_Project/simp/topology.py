from collections import deque
import math

import numpy as np


def _components(mask: np.ndarray, *, periodic: bool) -> list[dict]:
    """Find connected components and their independent periodic windings."""
    if (
        not isinstance(mask, np.ndarray)
        or mask.dtype != np.dtype(bool)
        or mask.ndim != 2
        or min(mask.shape) < 1
    ):
        raise ValueError("Expected a nonempty two-dimensional Boolean mask")
    rows, columns = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    lifted = np.zeros((*mask.shape, 2), dtype=np.int64)
    components = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        lifted[y0, x0] = (y0, x0)
        queue = deque([(int(y0), int(x0))])
        pixels, windings = 0, set()
        while queue:
            y, x = queue.popleft()
            pixels += 1
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                yy, xx = y + dy, x + dx
                if periodic:
                    yy, xx = yy % rows, xx % columns
                elif not (0 <= yy < rows and 0 <= xx < columns):
                    continue
                if not mask[yy, xx]:
                    continue
                candidate = lifted[y, x] + (dy, dx)
                if not seen[yy, xx]:
                    seen[yy, xx] = True
                    lifted[yy, xx] = candidate
                    queue.append((yy, xx))
                elif periodic:
                    difference = candidate - lifted[yy, xx]
                    if difference[0] % rows or difference[1] % columns:
                        raise ArithmeticError(
                            "Periodic displacement must be a multiple of the domain size"
                        )
                    winding = (int(difference[1] // columns), int(difference[0] // rows))
                    if winding != (0, 0):
                        if next(v for v in winding if v) < 0:
                            winding = tuple(-v for v in winding)
                        windings.add(winding)
        generators = sorted(windings)
        index = 0
        for i, (ax, ay) in enumerate(generators):
            for bx, by in generators[i + 1 :]:
                index = math.gcd(index, abs(ax * by - ay * bx))
        rank = 2 if index else int(bool(generators))
        components.append(
            {
                "pixels": pixels,
                "winding_generators": [list(v) for v in generators],
                "winding_rank": rank,
                "winding_index": index if rank == 2 else None,
                "winds_x": any(x != 0 for x, y in generators),
                "winds_y": any(y != 0 for x, y in generators),
                "spans_periodic_plane": rank == 2 and index == 1,
            }
        )
    return components
