"""Broadcasting and flattening of NUFFT inputs.

``jax_finufft`` packs every broadcastable leading dimension into cuFINUFFT's
``ntrans`` batch axis.  Warp arrays do not have JAX's broadcasting semantics,
so the exact policy is deferred to phase 2 of ``docs/TASKS.md``.

For now the module records the intended return shape and raises a clear error
if a caller reaches the unimplemented path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class BroadcastIndex:
    """How a flattened result is reshaped back to the user's layout."""

    broadcast_from: Sequence[int]
    broadcast_to: Sequence[int]
    expected_output_shape: Sequence[int]

    def unflatten(self, result):
        raise NotImplementedError(
            "BroadcastIndex.unflatten is part of the phase-2 batching work; "
            "see docs/TASKS.md."
        )


def broadcast_and_flatten_inputs(nufft_type, output_shape, source, *points):
    """Broadcast and flatten ``source``/``points`` for cuFINUFFT batch mode.

    Planned in phase 2.  The implementation will mirror
    ``jax_finufft.shapes.broadcast_and_flatten_inputs`` while operating on
    ``wp.array`` metadata and launch-time reshapes.
    """
    raise NotImplementedError(
        "Broadcasting/batching is scheduled for phase 2; see docs/TASKS.md."
    )
