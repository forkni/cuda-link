# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
TDPixelFormat — the mapping between TouchDesigner pixel format names and the wire format.

One place for what the .tox knows about TD pixel formats:
  - Sender direction: a TOP's pixelFormatName and its CUDA memory → (dtype, channels, flags)
    on the wire. resolve() decides, for the first cook and for each later frame.
  - Receiver direction: a wire Format → the Script TOP par.format name.
  - Float16: cudaMemory() cannot share it, so each float16 name has a float32 share target.
    The Sender marks such a stream with FLAGS_FLOAT16_SOURCE, and to_name() gives the
    receiver the 16-bit name back (ADR-0020).

The two directions are not a full round trip, and that is intended:
  - 1-channel names ("mono...", "a...") come back as "r..." on the receiver.
  - FLAGS_BGRA has no name of its own; it only tells the receiver the channel order.

The C++ Custom TOPs hold their own mapping (cpp_top/src/out_top/pixel_format_map.h); the
intended differences are listed in docs/CPP_TOP.md.

textDAT name: TDPixelFormat  (must match the importable module name inside the COMP namespace)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from SHMProtocol import (  # noqa: E402
    FLAGS_BGRA,
    FLAGS_FLOAT16_SOURCE,
    FLAGS_MONO_ALPHA,
    FORMAT_KIND_FLOAT,
    DtypeCodec,
)

if TYPE_CHECKING:
    from Importer import Format

# Map TD pixelFormatName values (op.pixelFormatName) → (dtype_str, num_channels).
# The sender uses the name to detect dtype changes that are invisible to cm.size/cm.data_type —
# specifically dtype-shrink transitions (e.g. float32→uint8) where TD keeps the old
# (larger) CUDA allocation unchanged, so neither cm.size nor cm.data_type reflects the change.
# pixelFormatName updates immediately on any format change (grow or shrink).
# Built from the TD Script TOP par.format menu names (Section 1 of pixel_format_probe.py).
# Float16 variants are included for completeness; the sender swaps them for their
# F16_CONVERT_TARGET name before the lookup, so they never resolve to float16.
NAME_TO_DTYPE: dict[str, tuple[str, int]] = {
    # RGBA
    "rgba32float": ("float32", 4),
    "rgba16fixed": ("uint16", 4),
    "rgba8fixed": ("uint8", 4),
    # RG
    "rg32float": ("float32", 2),
    "rg16fixed": ("uint16", 2),
    "rg8fixed": ("uint8", 2),
    # Mono (1 component)
    "mono32float": ("float32", 1),
    "mono16fixed": ("uint16", 1),
    "mono8fixed": ("uint8", 1),
    # Alpha-only (1 component)
    "a32float": ("float32", 1),
    "a16fixed": ("uint16", 1),
    "a8fixed": ("uint8", 1),
    # Mono+Alpha (2 components)
    "monoalpha32float": ("float32", 2),
    "monoalpha16fixed": ("uint16", 2),
    "monoalpha8fixed": ("uint8", 2),
    # Float16 variants (cudaMemory cannot share them; converted via F16_CONVERT_TARGET)
    "rgba16float": ("float16", 4),
    "rg16float": ("float16", 2),
    "mono16float": ("float16", 1),
    "a16float": ("float16", 1),
    "monoalpha16float": ("float16", 2),
    # "useinput", "rgb10a2fixed", "rgba11float" → NOT mapped (no reliable dtype/channel count)
}

# Float16 source → 32-bit float target requested via cudaMemory(pixelFormat=...).
# cudaMemory() cannot share float16 textures, but TD converts on the GPU before sharing,
# and the float32 result matches numpyArray() bit-exactly with the full range kept
# (pixel-format matrix probe, TD 2025.33230). Measured at 1280x720 RGBA, TD 2025.33230:
# cudaMemory() median 0.89 ms converted vs 0.86 ms native float32 (numpyArray() readback
# 3.4 ms), so no CPU round trip. The shared frame is 2x the bytes of the float16 source.
F16_CONVERT_TARGET: dict[str, str] = {
    "rgba16float": "rgba32float",
    "rg16float": "rg32float",
    "mono16float": "mono32float",
    "a16float": "a32float",
    "monoalpha16float": "monoalpha32float",
}


def channel_flags(pixel_format_name: str, channels: int, dtype: str) -> int:
    """Return the SHM channel-semantic flag bits for a TD source frame.

    FLAGS_MONO_ALPHA: 2-channel Mono+Alpha source (R+A, not R+G).
    FLAGS_BGRA: 4-channel uint8 frame. TD's cudaMemory() hands 8-bit RGBA textures
    over in B,G,R,A order (pixel-format matrix probe, TD 2025.33230); 16-bit and
    32-bit RGBA come back R,G,B,A.
    """
    flags = FLAGS_MONO_ALPHA if pixel_format_name.startswith("monoalpha") else 0
    if channels == 4 and dtype == "uint8":
        flags |= FLAGS_BGRA
    return flags


def to_wire(pixel_format_name: str) -> tuple[str, int, int] | None:
    """Map a TD pixelFormatName → (dtype, channels, flags), or None for a name with no mapping.

    None covers "", "useinput" and the packed formats: resolve() then takes dtype and
    channels from the CUDA memory itself.
    """
    mapped = NAME_TO_DTYPE.get(pixel_format_name)
    if mapped is None:
        return None
    dtype, channels = mapped
    return dtype, channels, channel_flags(pixel_format_name, channels, dtype)


class WireFormat(NamedTuple):
    """The format in which the Sender shares a frame, and where it comes from."""

    dtype: str
    channels: int
    flags: int
    # "name": the pixelFormatName is a mapped one.
    # "memory": the CUDA memory fits the channels that it reports.
    # "padding": the CUDA memory fits only another number of channels.
    source: str


def dtype_of_size(values: int, size: int | None, *, exact: bool = True) -> str | None:
    """The dtype of a block of `size` bytes that holds `values` numbers, or None.

    Only dtypes that TouchDesigner shares: 2 bytes are uint16, because cudaMemory() rejects float16.
    exact=False also takes a block that is a little larger or smaller.
    """
    if values <= 0 or not size:
        return None
    ratio = size / values
    return {1.0: "uint8", 2.0: "uint16", 4.0: "float32"}.get(ratio if exact else round(ratio, 1))


def memory_dtype(cm: Any) -> str | None:
    """The dtype of a CUDAMemoryRef with the channels that it reports, or None when none fits.

    The size decides, because after a format change data_type can be None or the one before.
    data_type only tells dtypes of one size apart.
    """
    values = cm.width * cm.height * cm.channels
    name = getattr(getattr(cm, "data_type", None), "name", None)
    if values > 0 and name in DtypeCodec.supported() and DtypeCodec.itemsize(name) * values == cm.size:
        return name
    return dtype_of_size(values, cm.size)


def resolve(pixel_format_name: str, cm: Any) -> WireFormat | None:
    """The one decision of the Sender: the wire format of a source TOP, or None when it has none.

    pixel_format_name is the name of the source, also for a float16 source, and cm its CUDAMemoryRef.

    A mapped name decides alone. It changes at once with the source, but the CUDA memory can stay:
    after a change to a smaller dtype TouchDesigner keeps the larger block, and its size then
    describes the old format.
    """
    share_name = F16_CONVERT_TARGET.get(pixel_format_name, pixel_format_name)
    mapped = to_wire(share_name)
    if mapped is not None:
        dtype, channels, flags = mapped
        if share_name != pixel_format_name:
            flags |= FLAGS_FLOAT16_SOURCE  # a TouchDesigner receiver makes a 16-bit texture again (ADR-0020)
        return WireFormat(dtype, channels, flags, "name")

    channels, source = cm.channels, "memory"
    dtype = memory_dtype(cm)
    if dtype is None:
        # A mono TOP can report 1 channel and still have a block with the 4 channels of RGBA.
        source = "padding"
        for channels in (4, 2):
            dtype = dtype_of_size(cm.width * cm.height * channels, cm.size)
            if dtype is not None:
                break
        else:
            return None
    return WireFormat(dtype, channels, channel_flags(pixel_format_name, channels, dtype), source)


def label(pixel_format_name: str, dtype: str, channels: int) -> str:
    """The format part of the sender's Status text: the TD name when it is a mapped one,
    otherwise the dtype and channel count taken from the CUDA memory."""
    if pixel_format_name in NAME_TO_DTYPE:
        return pixel_format_name
    return f"{dtype} {channels}ch"


def to_name(fmt: Format) -> str:
    """Map a Format value object → TouchDesigner Script TOP par.format string.

    Produces strings matching TD's internal par.format menu values, e.g.:
      (FLOAT, 32, 4, flags=0)               → "rgba32float"
      (UNSIGNED, 16, 4, flags=0)            → "rgba16fixed"
      (UNSIGNED, 8, 1, flags=0)             → "r8fixed"
      (FLOAT, 32, 2, flags=FLAGS_MONO_ALPHA) → "monoalpha32float"
      (FLOAT, 32, 2, flags=0)               → "rg32float"
      (FLOAT, 32, 4, flags=FLAGS_FLOAT16_SOURCE) → "rgba16float"

    TD uses these to allocate the Script TOP's output texture. Setting
    par.format before copyCUDAMemory ensures the texture is the right size
    for the incoming dtype, preventing partial writes into an oversized buffer.

    FLAGS_MONO_ALPHA is preserved in fmt.flags so that mono+alpha sources are
    correctly labelled in the par.format string and in Info/Status messages —
    the user's only signal that the channel layout is R+A (not R+G).
    """
    format_kind, bits_per_comp, num_comps, flags = fmt.kind, fmt.bits, fmt.num_comps, fmt.flags
    if num_comps == 2 and flags & FLAGS_MONO_ALPHA:
        ch = "monoalpha"
    else:
        ch = {1: "r", 2: "rg", 3: "rgb", 4: "rgba"}.get(num_comps, "rgba")
    suffix = "float" if format_kind == FORMAT_KIND_FLOAT else "fixed"
    if flags & FLAGS_FLOAT16_SOURCE and format_kind == FORMAT_KIND_FLOAT and bits_per_comp == 32:
        bits_per_comp = 16  # the source's depth; the frame data stays float32
    return f"{ch}{bits_per_comp}{suffix}"
