# ADR-0018: Same-major minimum version for the TD glue

**Status**: Accepted
**Date**: 2026-11-28
**Amends**: ADR-0014 rule 2 ("Version stamp, checked before import") and its rejected alternative
"Compatible-range check (same major.minor)".
**Applies to**: `td_exporter/CUDALinkBootstrap.py`, `td_exporter/CUDAIPCExtension.py`,
`src/cuda_link/__init__.py` (`__td_glue_min__`), `tests/td/test_glue_differential.py`,
`tests/fixtures/version_compat_vectors.json`.

---

## Context

ADR-0014 activates only an install whose `__version__` equals the bootstrap's `MIRROR_VERSION`.
Its reason: "the mirrors in the `.tox` and the package they alias must be the same code, or the
ctypes handle classes and the SHM protocol constants can silently diverge."

Since 2.0.0 the `.tox` ships no mirror DATs (library mode only). Every bare module name is
aliased to the *installed* package, so a version gap between the `.tox` and the install cannot
put a second copy of a module in the process. What the `.tox` still carries is the **TD glue**
(TDSender, TDReceiver, TDConfig, TDPixelFormat, TDHost, CUDAIPCExtension), which is never
aliased and imports the package, including its private modules.

Strict equality now costs more than it protects. StreamDiffusionTD projects of different
operator versions share one Base Folder venv. Each Start Stream found the other project's wheel,
reported "mismatch", and its one-click updater reinstalled its own wheel, downgrades included.
Opening the other project reversed it again, on every release.

## Decision

1. **Rule.** An install is compatible with a component when both versions are plain `X.Y.Z`,
   the majors are equal, and the install is at or above `MIRROR_VERSION`
   (`CUDALinkBootstrap.is_compatible`). Any other version string is compatible only when the
   two strings are equal. `MIRROR_VERSION` is now the *minimum*. A protocol break still bumps
   the major, so 1.x and 2.x never mix. This is not the "same major.minor" range ADR-0014
   rejected: newer minors of the same major are accepted, older ones are not.
2. **Glue floor.** `src/cuda_link/__init__.py` declares `__td_glue_min__`, the lowest glue
   version the package still supports. The bootstrap reads it from disk with the same
   no-import regex as `__version__`, and refuses a component whose `MIRROR_VERSION` is below it
   with `failure_kind = "glue_too_old"` (update the component, not the install). A release that
   breaks older glue raises the floor; it does not bump the major. An install without the field
   (before 2.3.0) has no floor.
3. **Guarantee.** The equality guarantee is replaced by a test:
   `tests/td/test_glue_differential.py` runs the frozen glue of each supported release
   (`tests/td/fixtures/glue_v<X.Y.Z>/`, one snapshot per release) against the current package in
   an isolated subprocess, and requires both engines to build. A snapshot below the floor must
   be refused as `glue_too_old` instead. The test is a required CI check; a release that turns it
   red either fixes the package or raises the floor.
4. **One rule, several copies.** Hosts that check versions outside TouchDesigner (the
   StreamDiffusionTD updater helper, the StreamDiffusion installer) keep their own copy of the
   rule. Each copy is tested against `tests/fixtures/version_compat_vectors.json`, copied
   byte-for-byte.

## Rejected alternatives

- **An explicit TD API number** (`TD_API`, `TD_API_MIN`) instead of semver. It decouples the
  check from release numbers, but adds one more number to bump by hand, and the major already
  marks the protocol break.
- **Both semver and a TD API number.** Two gates for one question.
- **A major bump for every glue-only break.** Simple, but it brings back the cross-major
  ping-pong for every host version in the field, though the protocol did not change.
- **Keep strict equality.** It is what caused the reinstall loop above.

## Consequences

**Positive:**

- Two components of the same major share one install; the newer install serves the older glue.
- A host updater no longer offers a same-major downgrade.
- `glue_too_old` points the user at the component (for StreamDiffusionTD, the About page), not at
  the install.

**Negative / trade-offs:**

- Each release must commit a glue snapshot and keep the differential test green.
- The rule exists in more than one repo; the shared vectors file is the only drift guard.
- A component never upgrades an install that is newer and compatible, so a host that wants the
  newest wheel must ask for it.

## Reopen condition

Reopen if a minor release must break older glue in a way the floor cannot express (for example,
only some features of older glue stop working), or if the differential test cannot model a real
break that reaches users.
