# Grid Geometry

This experiment trains and evaluates five phase-grid architectures: `PhaseGridUNet`, `PhaseGridUNetAxial`, `PhaseGridUNetDilated`, `PhaseGridUNetDirectional`, and `PhaseGridUNetLattice`. Architecture selection and strict checkpoint reconstruction are in `grid_geometry.phase.models.factory`.

All models return nine raw logits: cosine and sine for X and Y phase, pixel-coverage occupancy, and left, right, top, and bottom physical-boundary heatmaps. Dataset revision 9 stores images and compact geometry and known-region metadata; targets are reconstructed on the CPU. The known-pixel mask excludes artificial padding from supervision. Historical five-channel datasets and checkpoints are incompatible.

The numbered notebooks define the current generation, training, and evaluation workflows. Phase training can also use `python -m grid_geometry.phase.train --config configs/phase_baseline.toml`; paths and provisional settings must be configured for the local run. Global geometry defaults to D7.5; D7.6 and `boundary_aware` are experimental strategies. The boundary-aware search is limited to two cells around the occupancy proposal and uses provisional thresholds.

Use this package's uv environment. For subsequent runtime verification, run `uv run --locked pytest` here and evaluate independent real screenshots separately from training and calibration.
