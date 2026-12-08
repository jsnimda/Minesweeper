# Recognition Lab

Desktop inspection application for Minesweeper recognition. Geometry checkpoints use the grid-geometry nine-channel phase, occupancy and physical-boundary representation. The model loader supports all five phase architectures through the shared factory; historical five-channel checkpoints are incompatible.

The existing model-output inspector exposes phase, occupancy and four boundary channels. Global strategy settings offer D7.5, D7.6 and experimental boundary-aware recognition. Geometry, capture and overlay behavior must be verified on the target machine.

Use this component's uv environment. When runtime checks are authorized, run `uv run --locked pytest` from this directory.
