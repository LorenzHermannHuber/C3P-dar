# MAN TruckScenes example

Scene `1afca65c48f54dc0b5cbc6c4ebf47841`, frame 180: the top example in
`voxelnext_supplement_two_examples_with_cameras`.

- `sample_000180.h5`: saved BEV conditioning, per-camera depth estimates,
  radar targets, and frame metadata from the offline preprocessing pipeline.
- `camera_camera_*.png`: the four matching t0 camera views.
- `manifest.json`: frame identity and camera source records.

Depth is stored in meters; RGB conditioning is stored as uint8 and normalized
to [-1, 1] by the package loader. Camera images originate from MAN TruckScenes;
depth and conditioning are derived estimates, not depth ground truth.
