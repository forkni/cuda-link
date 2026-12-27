# Releasing

The steps for a release `X.Y.Z`, in order. The tag publishes: everything that can fail comes before
it. For the branch rules, see [BRANCHING.md](BRANCHING.md).

## 1. Version commit, on a branch from `development`

- Set `__version__` in `src/cuda_link/__init__.py`. Change `__td_glue_min__` only when this package
  no longer supports older TD glue ([ADR-0018](adr/0018-same-major-minimum-for-td-glue.md)).
- Run `python scripts/sync_td_wrapper.py`. It also stamps `MIRROR_VERSION`.
- In `CHANGELOG.md`, rename `[Unreleased]` to `[X.Y.Z] - <date>` and add a new empty
  `[Unreleased]`. This section becomes the release notes, word for word.
- Add the glue of the **previous** release from its tag as
  `tests/td/fixtures/glue_v<previous>/`: the six files that the folders beside it have
  (`glue_v2.5.0` also has two callback DATs, which `tests/td/test_frame_cycle.py` runs).

## 2. The `.tox` and the example project

- Work in **TouchDesigner 2025.32820**, the minimum build
  ([ADR-0017](adr/0017-minimum-td-build-2025-32820.md)). That build stops at a "File load version
  conflict" dialog when it opens a file that a newer build saved.
- Copy each code DAT from `td_exporter/`, then save the `.tox`: Step 8 of
  [TOX_BUILD_GUIDE.md](TOX_BUILD_GUIDE.md#step-8-save-as-tox). Update the three COMPs of
  `CUDA_Link_Example.toe` and save it in the same build.
- Before the save, remove the C++ TOPs of the previous release
  (`python scripts/install_cpp_top.py uninstall`). A COMP that finds another version turns yellow and
  shows a warning, and TouchDesigner saves both in the file. The `Status` must be `Idle` in the
  `.tox`.
- `TOXES/RELEASES.tsv` has one row: the new file, its sha256, and `td_build` 2025.32820.
- Remove the previous `.tox` with `git rm`. Its GitHub Release keeps it.

## 3. Checks on the last commit of the branch

- The whole `pytest` suite, and the [GPU gate](../TESTING_GUIDE.md#gpu-gate-scriptsgpu_gateps1).
- Live, in 2025.32820 and in the newest installed build: the new `.tox` and both C++ TOPs against a
  Python peer, with size changes.
- Merge the PR into `development`.

## 4. Trial build, publishes nothing

```bash
gh workflow run release.yml --ref development
```

A run without a tag builds and tests the wheels, and stops before the release job.

- Read the log of "Install native wheel and exercise the compiled extension": the 14 tests must
  **pass**. A green step alone does not show that.
- Download the `wheels` artifact and unpack the cp311 wheel. With TouchDesigner closed, install its
  DLLs and repeat the C++ TOP part of the live check in both builds. These DLLs come from another
  machine than a local build, and they are the ones that users get.

```bash
gh run download <run id> -n wheels -D <folder>
python scripts/install_cpp_top.py install --dll-dir <unpacked wheel>/cuda_link/td_plugins
```

TouchDesigner asks to allow each new DLL once ("New Plugin Detected").

## 5. `master` and the tag

- Bring `development` into `master` with a PR `release: cuda-link X.Y.Z`, and wait for green CI on
  `master`. Do not use the workflow of [BRANCHING.md](BRANCHING.md#how-promotion-actually-runs) for a
  release: GitHub starts no CI for a push that a workflow makes with its own token.
- Tag that commit: `git tag -a vX.Y.Z -m "Release vX.Y.Z"`, then `git push origin vX.Y.Z`. This runs
  `release.yml` again and creates the public GitHub Release.

## 6. Checks on the published files

- The release has four files: the `.tox`, `CUDA_Link_Example.toe` and two wheels. The `.tox` has the
  sha256 of `TOXES/RELEASES.tsv`.
- Install the cp311 wheel in an empty folder, import it, and check the version.

When a published release has a fault, release a fixed `X.Y.(Z+1)`. Do not move or reuse a tag:
someone can have the old files.
