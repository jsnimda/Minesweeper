# Grid Geometry

This experiment trains and evaluates five phase-grid architectures: `PhaseGridUNet`, `PhaseGridUNetAxial`, `PhaseGridUNetDilated`, `PhaseGridUNetDirectional`, and `PhaseGridUNetLattice`. Architecture selection and strict checkpoint reconstruction are in `grid_geometry.models.factory`.

All models return nine raw logits: cosine and sine for X and Y phase, pixel-coverage occupancy, and left, right, top, and bottom physical-boundary heatmaps. Dataset revision 9 stores images and compact geometry and known-region metadata; targets are reconstructed on the CPU. The known-pixel mask excludes artificial padding from supervision. Historical five-channel datasets and checkpoints are incompatible.

The numbered notebooks define the current generation, training, and evaluation workflows. Phase training can also use `python -m grid_geometry.training.train --config configs/phase_baseline.toml`; paths and provisional settings must be configured for the local run. Global geometry defaults to D7.5; D7.6 and `boundary_aware` are experimental strategies. The boundary-aware search is limited to two cells around the occupancy proposal and uses provisional thresholds.

Use this package's uv environment. For subsequent runtime verification, run `uv run --locked pytest` here and evaluate independent real screenshots separately from training and calibration.

### Checkpoint selection

Fresh runs maximize split-wide validation `fitness`: the arithmetic mean of
phase quality, whole-mask occupancy IoU and pooled four-channel boundary F1.
Phase quality is 1 minus mean absolute angular error divided by pi, averaged
over both axes and all phase-supervised pixels; undefined predicted phases
receive error pi. Boundary IoU and F1 threshold both prediction and target at
0.5 within the existing known mask, pooling TP/FP/FN across pixels and sides.
Undefined components leave fitness undefined (a validation error, not a silent
change of weights). The training loss is unchanged. Equal fitness is not an
improvement. To resume a historical loss-selected run, use its recorded
`selection_metric` explicitly; changing selection criteria on resume is rejected.
