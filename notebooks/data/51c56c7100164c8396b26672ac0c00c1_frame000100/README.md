# MAN TruckScenes example

Scene `51c56c7100164c8396b26672ac0c00c1`, frame 100: the motorway example
shown in `comparison_01_51c56c71_frame100`.

- `sample_000100.h5`: saved BEV conditioning, per-camera depth estimates,
  radar targets, and frame metadata from the offline preprocessing pipeline.
- `camera_camera_*.png`: the four matching t0 camera views, resolved using
  the camera sample-data tokens in the HDF5 metadata.
- `manifest.json`: frame identity and camera source records.

Depth is stored in meters; RGB conditioning is stored as uint8 and normalized
to [-1, 1] by the package loader. The notebook reads the saved results and does
not execute preprocessing. Camera images originate from MAN TruckScenes;
depth and conditioning are derived preprocessing outputs, not depth ground truth.
