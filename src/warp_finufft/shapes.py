"""Broadcasting and flattening of NUFFT inputs.

This is the Warp counterpart of ``jax_finufft.shapes``.  It computes the
broadcast leading shape from array metadata and records byte strides so the
backend can pass pointer offsets into cuFINUFFT without materialising a
broadcast copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


def _prod(values: Sequence[int]) -> int:
    out = 1
    for value in values:
        out *= int(value)
    return out


@dataclass(frozen=True)
class ArrayView:
    """Metadata needed to address a Warp array block by byte stride."""

    array: Any
    ptr: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: Any
    device: Any

    @classmethod
    def from_warp(cls, array):
        strides = getattr(array, "strides", None)
        if strides is None:
            # Contiguous fallback for exotic array-like objects.
            itemsize = int(array.dtype.itemsize)
            strides = (0,) * max(len(array.shape) - 1, 0) + (itemsize,)
            strides = tuple(
                itemsize * _prod(array.shape[i + 1 :])
                for i in range(len(array.shape))
            )
        return cls(
            array=array,
            ptr=int(array.ptr) if array.ptr is not None else 0,
            shape=tuple(int(n) for n in array.shape),
            strides=tuple(int(s) for s in strides),
            dtype=array.dtype,
            device=array.device,
        )

    def offset(self, index: Sequence[int]) -> int:
        return sum(int(i) * int(s) for i, s in zip(index, self.strides))


@dataclass(frozen=True)
class BroadcastIndex:
    """Broadcast metadata and pointer helpers for one flattened call."""

    source: ArrayView
    points: tuple[ArrayView, ...]
    targets: tuple[ArrayView, ...]
    target_shape: tuple[int, ...]
    in_axes: tuple[int, ...]
    bcast_axes: tuple[int, ...]
    in_shape: tuple[int, ...]
    bcast_shape: tuple[int, ...]
    source_extra: tuple[int, ...]
    output_extra: tuple[int, ...]
    expected_output_shape: tuple[int, ...]
    n_points: int
    n_target: int

    @property
    def size_in(self) -> int:
        return _prod(self.in_shape)

    @property
    def size_bcast(self) -> int:
        return _prod(self.bcast_shape)

    def full_index(self, i_in: int, i_trans: int = 0) -> tuple[int, ...]:
        idx_in = np.unravel_index(i_in, self.in_shape) if self.in_shape else ()
        idx_b = np.unravel_index(i_trans, self.bcast_shape) if self.bcast_shape else ()
        full = [0] * len(self.target_shape)
        for axis, value in zip(self.in_axes, idx_in):
            full[axis] = int(value)
        for axis, value in zip(self.bcast_axes, idx_b):
            full[axis] = int(value)
        return tuple(full)

    def _leading_stride(self, view: ArrayView, axis: int) -> int:
        lead_ndim = len(view.shape) - len(self.source_extra) if view is self.source else len(view.shape) - 1
        source_axis = axis - (len(self.target_shape) - lead_ndim)
        if source_axis < 0 or source_axis >= lead_ndim:
            return 0
        if int(view.shape[source_axis]) == 1:
            return 0
        return int(view.strides[source_axis])

    def source_ptr(self, i_in: int, i_trans: int = 0) -> int:
        full = self.full_index(i_in, i_trans)
        offset = sum(full[t] * self._leading_stride(self.source, t) for t in range(len(full)))
        return self.source.ptr + offset

    def point_ptr(self, dim: int, i_in: int) -> int:
        view = self.points[dim]
        full = self.full_index(i_in, 0)
        offset = sum(full[t] * self._leading_stride(view, t) for t in range(len(full)))
        return view.ptr + offset

    def target_ptr(self, dim: int, i_in: int, i_trans: int = 0) -> int:
        view = self.targets[dim]
        full = self.full_index(i_in, i_trans)
        offset = sum(full[t] * self._leading_stride(view, t) for t in range(len(full)))
        return view.ptr + offset

    def output_ptr(self, output: ArrayView, i_in: int, i_trans: int = 0) -> int:
        full = self.full_index(i_in, i_trans)
        offset = sum(full[t] * output.strides[t] for t in range(len(full)))
        return output.ptr + offset


def _leading_shape(view: ArrayView, extra: int) -> tuple[int, ...]:
    if len(view.shape) < extra:
        raise ValueError(
            f"array shape {view.shape} has fewer than {extra} trailing axes"
        )
    return view.shape[:-extra]


def _padded_stride(view: ArrayView, target_shape: tuple[int, ...],
                   extra: int) -> tuple[int, ...]:
    lead = _leading_shape(view, extra)
    lead_ndim = len(lead)
    strides = []
    for axis in range(len(target_shape)):
        source_axis = axis - (len(target_shape) - lead_ndim)
        if source_axis < 0 or lead[source_axis] == 1:
            strides.append(0)
        elif lead[source_axis] == target_shape[axis]:
            strides.append(int(view.strides[source_axis]))
        else:
            raise ValueError(
                f"cannot broadcast shape {view.shape} to leading shape "
                f"{target_shape}"
            )
    return tuple(strides)


def broadcast_and_flatten_inputs(
    nufft_type: int,
    output_shape: Sequence[int] | None,
    source,
    *points,
) -> BroadcastIndex:
    """Broadcast ``source``/``points`` and return pointer/index metadata.

    The returned output shape is the broadcast leading shape followed by the
    transform's extra axes: modes for type 1, points for type 2, target
    frequencies for type 3.
    """
    if nufft_type == 3:
        if len(points) % 2:
            raise ValueError("nufft3 requires an even number of point arrays")
        ndim = len(points) // 2
        source_points = points[:ndim]
        target_points = points[ndim:]
    elif nufft_type in (1, 2):
        ndim = len(points)
        source_points = points
        target_points = ()
    else:
        raise ValueError(f"Unsupported nufft_type: {nufft_type}")

    if ndim < 1 or ndim > 3:
        raise ValueError("Only 1-, 2-, and 3-dimensions are supported")

    source_view = ArrayView.from_warp(source)
    point_views = tuple(ArrayView.from_warp(p) for p in source_points)
    target_views = tuple(ArrayView.from_warp(p) for p in target_points)

    source_extra = ndim if nufft_type == 2 else 1
    source_lead = _leading_shape(source_view, source_extra)
    point_leads = [_leading_shape(v, 1) for v in point_views + target_views]
    point_lead = np.broadcast_shapes(*point_leads) if point_leads else ()
    target_shape = tuple(int(n) for n in np.broadcast_shapes(source_lead, point_lead))

    point_lead_padded = (1,) * (len(target_shape) - len(point_lead)) + tuple(point_lead)
    bcast_axes = tuple(
        axis
        for axis, (point_n, full_n) in enumerate(zip(point_lead_padded, target_shape))
        if point_n == 1 and full_n > 1
    )
    in_axes = tuple(axis for axis in range(len(target_shape)) if axis not in bcast_axes)
    in_shape = tuple(target_shape[axis] for axis in in_axes)
    bcast_shape = tuple(target_shape[axis] for axis in bcast_axes)

    n_points = int(point_views[0].shape[-1]) if point_views else 0
    n_target = 0
    if any(int(v.shape[-1]) != n_points for v in point_views):
        raise ValueError("all source point arrays must have the same length")
    if nufft_type == 1:
        if int(source_view.shape[-1]) not in (0, n_points):
            raise ValueError("type-1 source length must equal n_points or be zero")
    elif nufft_type == 3:
        if int(source_view.shape[-1]) not in (0, n_points):
            raise ValueError("type-3 source length must equal n_points or be zero")
        n_target = int(target_views[0].shape[-1]) if target_views else 0
        if any(int(v.shape[-1]) != n_target for v in target_views):
            raise ValueError("all target arrays must have the same length")
    else:
        if any(int(n) <= 0 for n in source_view.shape[-ndim:]):
            raise ValueError("source mode dimensions must be positive")
        n_target = 0

    if nufft_type == 1:
        output_extra = tuple(int(n) for n in output_shape or ())
        if len(output_extra) != ndim:
            raise ValueError(f"output_shape must have length {ndim}")
        if any(n <= 0 for n in output_extra):
            raise ValueError("output_shape entries must be positive")
    elif nufft_type == 2:
        output_extra = (n_points,)
    else:
        output_extra = (n_target,)

    expected_output_shape = target_shape + output_extra
    return BroadcastIndex(
        source=source_view,
        points=point_views,
        targets=target_views,
        target_shape=target_shape,
        in_axes=in_axes,
        bcast_axes=bcast_axes,
        in_shape=in_shape,
        bcast_shape=bcast_shape,
        source_extra=tuple(source_view.shape[-source_extra:]),
        output_extra=output_extra,
        expected_output_shape=expected_output_shape,
        n_points=n_points,
        n_target=n_target,
    )
