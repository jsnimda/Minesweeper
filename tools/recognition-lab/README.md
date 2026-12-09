# Recognition Lab

Desktop inspection application for Minesweeper recognition. Geometry checkpoints use the grid-geometry nine-channel phase, occupancy and physical-boundary representation. The model loader supports all supported nine-channel phase architectures through the shared factory; historical five-channel checkpoints are incompatible.

Geometry uses the same compact boundary-first recognizer and batched predictor as global evaluation. Detailed model-output, local-validation and global-fusion inspection is temporarily unavailable during migration; source overlays, geometry status, timing and cell recognition remain available. Geometry, capture and overlay behavior must be verified on the target machine.

Use this component's uv environment. When runtime checks are authorized, run `uv run --locked pytest` from this directory.
