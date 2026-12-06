"""Preprocess an extracted MAN TruckScenes dataset into per-frame HDF5 files.

python -m c3pdar.data.create_hdf5_dataset_scene --config configs/preprocessing/truckscenes.yaml
Use --scene TOKEN to process one scene. Requires RadarGen's preprocessing dependencies.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from c3pdar import REPOSITORY
from c3pdar.data.hdf5_samples import annotation_payload, write_sample


def frame_metadata(adapter, t0, t1, cfg, split):
    import numpy as np
    from radargen.datasets.truckscenes.config import TRUCKSCENES_RADAR_SENSORS
    from radargen.datasets.truckscenes.reader import get_sensor_from_global
    ref_token = t0[adapter.reference_sensor]
    ref_record = adapter.trucksc.get("sample_data", ref_token)
    flat = adapter.get_ref_to_vehicle_flat_up_transform(ref_token)
    _, _, global_to_ref = get_sensor_from_global(adapter.trucksc, ref_token)
    cameras = list(adapter.camera_views)
    radars = [name for name in TRUCKSCENES_RADAR_SENSORS if name in t0]
    metadata = {
        "sample_token": ref_record["sample_token"], "split": split,
        "dataset_version": cfg["dataset_version"],
        "reference_sensor": adapter.reference_sensor, "reference_sample_data_token": ref_token,
        "reference_timestamp_us": np.int64(ref_record["timestamp"]),
        "reference_is_key_frame": bool(ref_record["is_key_frame"]),
        "camera_names": cameras, "radar_names": radars,
        "camera_intrinsics": np.asarray(adapter.get_camera_intrinsics(t0)),
        "camera_to_reference": np.asarray(adapter.get_camera_extrinsics(t0, ref_token)),
        "reference_to_flat_up": flat, "global_to_flat_up": flat @ global_to_ref,
        "map_resolution": np.int64(cfg["resolution"]), "point_limit": cfg["point_limit"],
        "conditioning_coordinate_range": adapter.normalization.coordinate_range,
        "nsweeps": np.int64(cfg["nsweeps"]), "sigma": cfg["sigma"],
        "frustum_camera_views": cfg.get("filter_camera_views") or cameras,
        "range_filter": "abs(x) < point_limit AND abs(y) < point_limit",
        "normalization_json": json.dumps(vars(adapter.normalization)),
        "configuration_json": json.dumps(cfg),
        "annotation_policy": "original_reference_parent_sample_global_annotations_no_interpolation",
    }
    for prefix, names, frame in (("camera_t0", cameras, t0), ("camera_t1", cameras, t1), ("radar_t0", radars, t0)):
        records = [adapter.trucksc.get("sample_data", frame[name]) for name in names]
        metadata[f"{prefix}_sample_data_tokens"] = [frame[name] for name in names]
        metadata[f"{prefix}_timestamps_us"] = np.asarray([r["timestamp"] for r in records], dtype=np.int64)
        metadata[f"{prefix}_sample_tokens"] = [r["sample_token"] for r in records]
    return metadata


def conditioning_maps(adapter, t0, t1, models, device, cfg):
    from radargen.bev_condition_maps.core import create_bev_maps_from_camera_data
    from radargen.bev_condition_maps.transforms import transform_depth_points_to_bev

    depth = {}

    def transform(outputs):
        for camera, value in zip(adapter.camera_views, outputs):
            depth[camera] = value["depth"].detach().cpu().numpy().copy()
        return transform_depth_points_to_bev(
            adapter, outputs, t0, adapter.camera_views, t0[adapter.reference_sensor])

    timestamps = zip(adapter.get_camera_timestamps(t0), adapter.get_camera_timestamps(t1))
    norm = adapter.normalization
    maps = create_bev_maps_from_camera_data(
        camera_images_t0=adapter.load_camera_images(t0),
        camera_images_t1=adapter.load_camera_images(t1),
        camera_intrinsics=adapter.get_camera_intrinsics(t0),
        transform_fn=transform, models=models, device=device,
        dts=[abs(b - a) / 1e6 for a, b in timestamps],
        resolution=cfg["resolution"], coordinate_range=norm.coordinate_range,
        doppler_min=norm.doppler_min, doppler_max=norm.doppler_max,
        use_batched_inference=cfg["use_batched_inference"])
    return maps, depth


def radar_targets(adapter, frame, device, cfg):
    """Keep continuous detections before pixel deduplication for the PPP targets."""
    import numpy as np
    from radargen.radar_maps.creator import filter_by_range, normalize_to_image_coords, deduplicate_by_pixel
    from radargen.radar_maps.map_creation import create_radar_pd_map, create_radar_rcs_map, create_radar_doppler_map

    radar = adapter.load_radar_pointcloud(frame, nsweeps=cfg["nsweeps"])
    transform = adapter.get_ref_to_vehicle_flat_up_transform(frame[adapter.reference_sensor])
    radar = adapter.filter_by_camera_frustum(
        radar, frame, camera_views=cfg.get("filter_camera_views"), ref_to_points_transform=transform)
    radar = filter_by_range(radar, cfg["point_limit"])
    size = cfg["resolution"]
    pixels = deduplicate_by_pixel(normalize_to_image_coords(radar, cfg["point_limit"], size))
    if len(pixels) == 0:
        return tuple(np.zeros((size, size), dtype=np.float32) for _ in range(3)), radar
    xy = pixels[:, :2].T
    norm = adapter.normalization
    maps = (
        create_radar_pd_map(xy, size, device=device, sigma_range=(cfg["sigma"], cfg["sigma"])),
        create_radar_rcs_map(xy, pixels[:, 6], size, rcs_min=norm.rcs_min, rcs_max=norm.rcs_max),
        create_radar_doppler_map(xy, pixels[:, 7], size),
    )
    return maps, radar


def run(cfg):
    root = Path(cfg["dataset_dir"]).expanduser().resolve()
    for name in ("samples", "sweeps", cfg["dataset_version"]):
        if not (root / name).is_dir():
            raise FileNotFoundError(f"Missing TruckScenes directory: {root / name}")
    sys.path.insert(0, str(REPOSITORY / "third_party/RadarGen"))
    import torch
    from radargen.bev_condition_maps.foundation_models import load_models
    from radargen.datasets.registry import get_adapter

    if cfg["nsweeps"] != 1:
        raise ValueError("PPP preprocessing requires nsweeps=1")
    adapter = get_adapter(name="truckscenes", dataset_dir=str(root),
                          dataset_version=cfg["dataset_version"], camera_views=cfg.get("camera_views"))
    if cfg["point_limit"] != adapter.normalization.coordinate_range:
        raise ValueError("point_limit must match RadarGen's conditioning coordinate range")
    scene = cfg.get("scene_token")
    scenes = [(split, token, frames) for split in cfg["splits"]
              for token, frames in adapter.iter_scenes(split, filter_fn=lambda token: scene is None or token == scene)]
    if not scenes:
        raise ValueError("No scenes found for the selected split and scene")
    settings = {k: v for k, v in cfg.items() if k not in ("dataset_dir", "output_root", "scene_token", "splits", "device")}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()
                               + Path(__file__).read_bytes()
                               + Path(__file__).with_name("hdf5_samples.py").read_bytes()).hexdigest()
    output = Path(cfg["output_root"]).expanduser().resolve()
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    models = None
    for split, token, frames in scenes:
        directory = output / token
        if directory.exists():
            marker_path = directory / "_SUCCESS.json"
            if marker_path.is_file() and json.loads(marker_path.read_text()).get("signature") == signature:
                print(f"Skip completed scene: {token}", flush=True)
                continue
            raise FileExistsError(f"Incomplete or incompatible scene output: {directory}")
        if len(frames) < 2:
            raise ValueError(f"Scene {token} has fewer than two frames")
        if models is None:
            depth, seg, processor, flow = load_models(device)
            models = dict(depth=depth, segmentation=seg, segmentation_processor=processor, flow=flow)
        files = {}
        for index, (t0, t1) in enumerate(zip(frames, frames[1:])):
            conditions, depth = conditioning_maps(adapter, t0, t1, models, device, cfg)
            targets, radar = radar_targets(adapter, t0, device, cfg)
            metadata = frame_metadata(adapter, t0, t1, cfg, split)
            boxes = annotation_payload(adapter.trucksc, metadata["sample_token"])
            path = write_sample(output, token, index, conditions, depth, targets, radar, metadata, boxes)
            files[path.name] = path.stat().st_size
            print(f"{token}: {index + 1}/{len(frames) - 1}", flush=True)
        marker = dict(scene=token, signature=signature, expected_frames=len(frames),
                      expected_pairs=len(files), files=files)
        temporary = directory / "_SUCCESS.json.tmp"
        temporary.write_text(json.dumps(marker, sort_keys=True) + "\n")
        temporary.replace(directory / "_SUCCESS.json")


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPOSITORY / "configs/preprocessing/truckscenes.yaml")
    parser.add_argument("--scene", help="process only this scene token")
    parser.add_argument("--split", choices=("train", "val"), help="process only this split")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.scene:
        cfg["scene_token"] = args.scene
    if args.split:
        cfg["splits"] = [args.split]
    run(cfg)


if __name__ == "__main__":
    main()
