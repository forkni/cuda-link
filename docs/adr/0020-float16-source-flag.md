# ADR-0020: Float16 source flag

**Status**: Accepted
**Date**: 2026-12-26
**Applies to**: `src/cuda_link/shm_protocol.py`, `td_exporter/TDSender.py`,
`td_exporter/TDPixelFormat.py`, `td_exporter/TDHost.py`, `cpp_top/src/core/shm_layout.h`,
`cpp_top/src/in_top/`.

---

## Context

TouchDesigner does not share a 16-bit float TOP with CUDA through `cudaMemory()`. So the `.tox` Sender
asks for the same frame as float32, which TouchDesigner converts on the GPU without a loss. The stream
then says "float32", and nothing in it says that the source was 16-bit.

A user who sends a 16-bit float TOP through the `.tox` therefore gets a 32-bit texture in the receiving
TouchDesigner, in the In TOP and in the `.tox` Receiver. The picture is right, but the texture and
every TOP after it use twice the GPU memory, and the format is not the one that was sent.

The `.tox` Receiver had the same result with a stream that is float16, for example from the C++ Out TOP.

## Decision

1. **One flag in the stream header.** `FLAGS_FLOAT16_SOURCE` (bit 3, `0x0008`) says that the frame data
   is float32 and was converted from a float16 source. The `.tox` Sender sets it. It has a meaning only
   together with float32 data. The data does not change, and the SHM protocol stays at v0.6: a receiver
   that does not know the bit ignores it and shows 32-bit, as before.
2. **C++ In TOP.** With Pixel Format at Use Input, the output has the format of the source. The kernel
   of the Common page converts the frame. A user who selects a 32-bit format gets the frame data as it
   is, without a warning. At equal sizes the kernel now always takes the nearest texel, which is the
   texel itself. Bilinear could mix in a neighbour, because the sample position is rounded.
3. **`.tox` Receiver.** `MonoAlphaFix`, the Reorder TOP after `ImportBuffer`, makes the 16-bit texture.
   The component turns it on for each 16-bit float format, sets its Pixel Format, and sets its channels
   at each change, because the TOP also has its older job for Mono+Alpha. This works for a stream with
   the flag and for a stream that is float16.
4. **Python receivers get float32**, as before. They can read the flag in `Format.flags`.

Tested in TouchDesigner 2025.33550 for all five 16-bit float formats: `copyCUDAMemory` makes a 32-bit
texture from float32 data, also when the Script TOP has a 16-bit Pixel Format. A Null TOP and an Out TOP
with a 16-bit Pixel Format pass the 32-bit texture on. A Reorder TOP makes the 16-bit texture, and each
pixel is equal to the source.

## Rejected alternatives

- **Send float16 data from the `.tox`.** It would halve the bytes per frame. TouchDesigner's Python
  cannot do it without a CUDA kernel of its own, and the `.tox` does not need CuPy today. The C++ Out TOP
  already sends float16. (Since 2.6.0 `cuda_ipc_wrapper.py` has such a kernel for the other direction,
  float16 to float32, for the `.tox` Receiver.)
- **The per-slot flags of the slot meta.** They are free too, and a switch between 16-bit and 32-bit
  would then not open the stream again. But a receiver selects its texture from the stream header, and
  all other format facts are there.
- **A new parameter on the receivers.** The user would have to know what the sender's source is.
- **Always 16-bit output for a float32 stream.** It loses precision for a true 32-bit source.

## Consequences

**Positive:**

- A 16-bit float TOP arrives as a 16-bit float TOP, with equal pixels, on both receivers.
- The texture and the TOPs after it use half the GPU memory of before.

**Negative / trade-offs:**

- The frame still crosses as float32, with twice the bytes of the source.
- Both receivers do one more GPU pass per frame for these streams. The In TOP shows it as `converted` = 1
  in its Info CHOP.
- A switch of the source between 16-bit and 32-bit float now opens the stream again, because the header
  changes. Before, it changed nothing.
- Both sides need the new version. With an older sender or receiver the output stays 32-bit.
- An alpha-only source still arrives as mono, as in all other bit depths.

## Reopen condition

Reopen if TouchDesigner shares float16 textures through `cudaMemory()`. The Sender can then send
float16 data, and the flag is no longer necessary.
