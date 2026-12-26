# ADR-0019: Sender directory

**Status**: Accepted
**Date**: 2026-12-26
**Applies to**: `src/cuda_link/sender_directory.py`, `src/cuda_link/exporter.py`,
`td_exporter/TDSender.py`, `td_exporter/CUDAIPCExtension.py`, `scripts/tox_sender_menu.py`,
`cpp_top/src/core/sender_directory.h`,
`cpp_top/src/common/sender_directory_win.h`, `cpp_top/src/out_top/`, `cpp_top/src/in_top/`.

---

## Context

A receiver finds a sender by its segment name only. The user must know the name and type it in both
places. Nothing on the machine says which senders run.

Since 2.4.0 a name has one live sender: a sender that finds a live sender in the segment is refused.
That check reads the segment, and the segment gets its header only after the GPU allocations. Two
gaps were left:

- Two senders that start in the same instant both find the name free, and both take it.
- The segment names the process of its sender, not the sender. So a `.tox` Sender cannot see that
  the segment of its own process belongs to a C++ Out TOP, and takes the name over. When both wait
  for one name, both start.

Spout solves the first problem of the user with a shared list of sender names, which every receiver
shows as a menu.

## Decision

1. **One shared list.** On Windows, all senders of a session share a named mapping
   `cudalink_senders_v1`, guarded by the named mutex `cudalink_senders_v1_mutex`. Each listed sender
   keeps its handle to the mapping open, because the mapping lives only while a process holds it.
   No service and no file: when the last sender ends, the list is gone. On other systems
   `list_senders()` returns an empty list and a sender starts as before.
2. **Layout.** A 32-byte header (magic, layout version, record count, record size), then 64 records
   of 224 bytes, all little-endian:

   | Offset | Size | Field |
   |---|---|---|
   | 0 | 4 | `sender_pid`, 0 for an empty record |
   | 4 | 4 | kind: 1 Python, 2 `.tox`, 3 C++ |
   | 8 | 8 | `claimed_at`, `GetTickCount64` in ms |
   | 16 | 128 | segment name, UTF-8, zero-terminated |
   | 144 | 64 | program name, UTF-8, zero-terminated |
   | 208 | 16 | reserved, zero |

   Size, format and shutdown state are not copied here: they stay in the segment of the sender. A
   changed layout gets a new mapping name (`_v2`). The SHM protocol stays at v0.6. A byte fixture
   holds the Python and the C++ layout together.
3. **Claim before the allocation, remove at the end.** A sender takes the mutex twice, for a few
   microseconds, and never during a CUDA call:
   - **Claim**, in the name check before the first GPU allocation. The sender is refused when
     another record has its name, the process of that record runs, and either the segment of that
     process is live or the claim is younger than 5 seconds. The 5 seconds cover the allocation,
     when the segment does not exist yet. They also free a claim whose removal failed.
   - **Remove**, after the shutdown flag is set in the segment, and on each path where a start
     fails.
4. **The segment stays the authority.** The directory adds a refusal; it never permits a name that
   the segment check of 2.4.0 refuses. So a sender older than 2.5.0, which is in no list, keeps its
   name.
5. **A reader trusts nothing.** It copies the records, gives the mutex back, and then lists a record
   only when all fields are valid, the segment exists, names the same process and has the shutdown
   flag clear, and that process runs. So a crashed sender leaves the list at the next read. A
   claimer uses the record of an ended process again.
6. **Short waits.** The cook thread must not stall: 10 ms to read, 100 ms to claim or remove, and no
   wait for a refused sender that asks again on each cook. A reader that gets no mutex reads
   without it, because it checks each field anyway. A sender that gets no mutex writes nothing and
   starts unlisted. A mutex that a killed process abandoned counts as taken.
7. **The kind tells two senders of one process apart.** `Exporter.open()` gets an optional
   `sender_kind`, default Python; the `.tox` Sender passes its own. An `Exporter` refuses a name that
   a C++ record of its own process holds, and the Out TOP refuses the reverse. Two senders of the
   same side in one process stay with the checks that exist (`_OPEN_EXPORTERS`, `SenderNameClaim`).
8. **Python interface.** `cuda_link.list_senders() -> list[SenderInfo]`.
9. **C++ In TOP.** A new menu
   `Sender` offers the names of the live senders. `Ipcmemname` stays a text field. While a sender is
   selected in the menu, its name is used and `Ipcmemname` is greyed out; the first entry, "Use IPC
   Mem Name", is the default, so a saved project works as before. The menu also shows the selected
   name when that sender does not run, marked "(not running)". TouchDesigner asks for the menu on
   each frame while a parameter window is open, so the TOP reads the directory at most every 250 ms.
   Two rules for the menu code, both found in the test of 2026-12-26 (2025.32820 and 2025.33550):
   - The first entry has the value `-`. An entry with an empty value leaves the whole menu empty,
     although `addMenuEntry` returns true.
   - The selected name comes from the last cook. Read in `buildDynamicMenu`, the parameter can be
     empty, and the field then turns red with no text.
10. **`.tox` Receiver.** Its `Ipcmemname` becomes a string menu (`StrMenu`): still a text field, with
    the running senders in a menu beside it. A custom parameter of a COMP can do what the plugin API
    cannot. `CUDAIPCExtension.sender_menu()` fills it, at most every 250 ms, and gives a `.tox`
    Sender no entries. TouchDesigner evaluates a menu source once and keeps the result, so the
    function reads a `tdu.Dependency` and marks it as modified 250 ms later. The menu is then new
    each time a parameter window shows it, and nothing runs while no window does. A list that
    changes while the user types ends the edit, with the text that was typed so far. `scripts/tox_sender_menu.py` converts the parameter when the `.tox` is saved
    for a release, and keeps its value, expression, help and place. Tested in 2025.32820 and
    2025.33550: an unlisted name, an expression, and a save and reload.
11. **No menu lists a sender of its own process.** CUDA IPC does not work inside one process.

## Rejected alternatives

- **A name with a suffix** (`name_1`) for the second sender, as Spout does. The receiver keeps the
  old name and shows the wrong stream, with no error on either side.
- **A named kernel object per sender name** as the claim. It ends with its process and closes the
  same-instant gap, but it gives no list, so the menu would need a second mechanism.
- **`Ipcmemname` itself as the menu.** Tested on 2026-12-26 in 2025.32820 and 2025.33550: saved
  names stay, and a name that is not in the menu still connects. But the plugin API makes a plain
  drop-down (parameter style `Menu`, not `StrMenu`): nobody can type a name in it, and a name that is
  not in the list shows as an empty field.
- **A menu that writes its choice into `Ipcmemname`.** The plugin API cannot set a parameter.
- **A field in the segment header.** It changes the protocol, and the segment does not exist yet
  while the sender allocates.
- **A file or a registry key.** It stays after a crash or a power loss.
- **Hold the mutex during the allocation.** It needs no age rule, but one slow `cudaMalloc` would
  stop the start of every other sender.

## Consequences

**Positive:**

- A user picks a running sender from the menu.
- Two senders that start in the same instant no longer share a name, in one process or in two.
- The conflict between a `.tox` Sender and an Out TOP in one TouchDesigner is closed in both
  directions.

**Negative / trade-offs:**

- Two senders can still both take a name when one of them is not in the list: the mutex wait ran
  out, the name is longer than 127 bytes in UTF-8, all 64 records are in use, or the sender is older
  than 2.5.0.
- When a program that runs as administrator makes the mapping first, Windows can refuse it to the
  other programs. They then start unlisted until that mapping is gone.
- A process that is killed while a claim is younger than 5 seconds does not block the name, but a
  start that hangs in the allocation for more than 5 seconds loses its claim. The segment check
  after the allocation still runs in the C++ TOP.
- `.tox` glue older than 2.5.0 is listed as Python, because it does not pass its kind. In one
  TouchDesigner, the rules of decision 7 still hold for it.
- One more module in the mirror set, and one more layout that exists in Python and in C++.

## Reopen condition

Reopen if users run more than 64 senders in one session, if normal and administrator programs must
see each other, or if the plugin API gets a dynamic menu with an editable text field.
