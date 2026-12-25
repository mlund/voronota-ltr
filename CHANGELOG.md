# Changelog

## Unreleased

### Added

- `GpuTwoBody` sums weighted areas, so bodies with `TwoBody::with_weights` no longer need the CPU.
  Unweighted bodies run the same kernel as before.

### Deprecated

- `TwoBodyError::WeightedUnsupported`, which is never returned any more.

## 0.9.1

### Fixed

- The source distribution no longer packs its own build output, which newer maturin
  releases did until the disk filled.

## 0.9.0

### Added

- `TwoBody::with_weights`: per-ball weights, so a face between selected balls i and j counts as
  (w_i + w_j)/2 times its area. Unit weights give the unweighted areas exactly.
- `TwoBody::is_weighted`, and `GpuTwoBody::new` refuses a weighted body
  (`TwoBodyError::WeightedUnsupported`): the kernel sums unweighted areas.

## 0.8.0

### Added

- `TwoBody` and `RigidPose`: the summed contact area between selected balls of two rigid bodies,
  over many poses of the second. Balls far from the other body are culled, which leaves every area
  unchanged.
- `GpuTwoBody`, behind the new `wgpu` feature: the same areas on a GPU, natively or in a browser
  (WebGPU), in f32. A pose the kernel can't hold is recomputed on the CPU. For a
  coarse-grained protein dimer at 10⁴ poses it is about 11× faster than all ten cores of an Apple M4.

## 0.7.1

### Fixed

- `UpdateableTessellation` could return wrong contacts, areas and volumes after a large move. The
  spatial grid removed a moved sphere from the cell of its new position instead of its old one, so
  a sphere that changed cell stayed registered in both and neighbour searches listed it twice.
  Spheres now leave their old cells before their positions are updated, as in the C++
  `update_sphere`, and a shifted grid offset now triggers a full rebuild.
- A regression test compares per-ball volumes after a large rigid move. The existing incremental
  tests moved spheres too little to change grid cell and did not compare volumes.

## 0.7.0

### Changed

- Breaking Rust API: `Results::sas_areas()` and `Results::volumes()` now return
  `Vec<CellMeasure>` instead of `Vec<Option<f64>>`.
- Python tessellation results now include dense `cell_states`, `sas_areas`, and `volumes` lists.
- The Python module exposes its package version as `voronota_ltr.__version__`.
- Implementations of the public `Results` trait must classify their per-ball measures explicitly.
- `TessellationResult` carries private completeness state and can no longer be constructed with an
  external struct literal; obtain it from the compute APIs.

### Fixed

- Hidden or contained balls are no longer mistaken for detached balls with full-sphere measures.
- Missing-cell full-sphere fallbacks can no longer inflate molecular volumes as the probe radius
  grows.
- Geometrically empty cells are represented as zero rather than an ambiguous missing value.
- Group-filtered cell measures report `NotComputed`; this state survives serde round trips.
- Python list input works without NumPy installed. NumPy remains optional unless arrays are used.

### Compatibility

- The CLI JSON schema remains unchanged: its `sas_areas` and `volumes` arrays still contain a
  float or `null`. Rust and Python callers should use the explicit cell states when the distinction
  between an empty and an unavailable cell matters.
- Serde can read older `TessellationResult` data that lacks the new completeness marker.

See [Cell measures in 0.7](docs/cell-measures.md) for migration examples.
