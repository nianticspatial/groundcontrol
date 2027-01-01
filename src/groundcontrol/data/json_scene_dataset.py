"""Self-contained JSON scene dataset (NeRF / DL3DV-style transforms.json).

Allows running GroundControl inference directly on a directory containing:
  - ``transforms.json`` with camera poses, intrinsics, roles (``input`` / ``target``),
    and satellite metadata
  - input street-level images (``file_path`` relative to the JSON directory)
  - a north-up satellite image (``satellite.file_path``)

Target frames do not require ground-truth images (``file_path: null`` or omitted).
If ground-truth target images are provided, they are loaded and evaluated normally.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as T
from omegaconf import ListConfig
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Default ENU-to-reference rotation used by GroundControl (X=East, Y=Down, Z=North).
DEFAULT_REFERENCE_ROTATION = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float32,
)


def _normalize_resolution(resolution: Union[int, Tuple[int, int], List[int], ListConfig]) -> Tuple[int, int]:
    if isinstance(resolution, (int, float)):
        side = int(resolution)
        return (side, side)
    if isinstance(resolution, (tuple, list, ListConfig)):
        parts = [int(x) for x in resolution]
        if len(parts) == 1:
            return (parts[0], parts[0])
        if len(parts) == 2:
            return (parts[0], parts[1])
    raise ValueError(f"Unsupported resolution: {resolution!r}")


def _resolve_scene_path(scene_path: Union[str, Path]) -> Path:
    path = Path(scene_path).expanduser()
    if path.exists():
        return path.resolve()
    # Fall back to resolving relative to repository root (two levels above src/groundcontrol).
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / path
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(
        f"Scene path not found: {scene_path} (checked {path.resolve()} and {candidate.resolve()})"
    )


def _discover_scene_jsons(scene_path: Path) -> List[Path]:
    if scene_path.is_file():
        return [scene_path]
    direct = scene_path / "transforms.json"
    if direct.is_file():
        return [direct]
    nested = sorted(scene_path.glob("*/transforms.json"))
    if nested:
        return nested
    raise FileNotFoundError(
        f"No transforms.json found at {scene_path} or in its immediate subdirectories."
    )


def _parse_intrinsics(frame: Dict[str, Any], meta: Dict[str, Any]) -> np.ndarray:
    if "intrinsics" in frame:
        K = np.asarray(frame["intrinsics"], dtype=np.float32)
        if K.shape == (3, 3):
            return K.copy()
        raise ValueError(f"Expected 3x3 intrinsics matrix, got shape {K.shape}")

    fl_x = frame.get("fl_x", meta.get("fl_x"))
    fl_y = frame.get("fl_y", meta.get("fl_y", fl_x))
    cx = frame.get("cx", meta.get("cx"))
    cy = frame.get("cy", meta.get("cy"))
    if fl_x is None or fl_y is None or cx is None or cy is None:
        raise ValueError(
            "Each frame (or top-level JSON) must define either a 3x3 'intrinsics' matrix "
            "or pinhole parameters ('fl_x', 'fl_y', 'cx', 'cy')."
        )
    return np.array(
        [
            [float(fl_x), 0.0, float(cx)],
            [0.0, float(fl_y), float(cy)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


class JsonSceneDataset(Dataset):
    """Dataset loader for self-contained JSON scene directories."""

    def __init__(self, config: Dict[str, Any], mode: str = "val"):
        self.config = config
        self.mode = mode
        scene_path_raw = config.get("scene_path") or config.get("data_dir")
        if not scene_path_raw:
            raise ValueError("JsonSceneDataset requires 'scene_path' (or 'data_dir') in config.")

        self.scene_root = _resolve_scene_path(scene_path_raw)
        self.scene_jsons = _discover_scene_jsons(self.scene_root)
        self.resolution = _normalize_resolution(config.get("resolution", (576, 576)))
        self.sat_resolution = int(config.get("satellite_resolution", 512))
        self.to_normalized_tensor = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        logger.info(f"JsonSceneDataset loaded {len(self.scene_jsons)} scene(s) from {self.scene_root}")

    def __len__(self) -> int:
        return len(self.scene_jsons)

    def _load_image_and_scale_intrinsics(
        self,
        image_path: Path,
        intrinsics: np.ndarray,
        src_w: int | None,
        src_h: int | None,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        target_w, target_h = self.resolution
        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size
        base_w = int(src_w) if src_w is not None else orig_w
        base_h = int(src_h) if src_h is not None else orig_h

        if (orig_w, orig_h) != (target_w, target_h):
            img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)

        K = intrinsics.copy()
        if base_w != target_w or base_h != target_h:
            K[0, :] *= float(target_w) / float(base_w)
            K[1, :] *= float(target_h) / float(base_h)

        return self.to_normalized_tensor(img), K

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        json_path = self.scene_jsons[idx]
        scene_dir = json_path.parent
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        frames = meta.get("frames", [])
        if not frames:
            raise ValueError(f"No frames found in {json_path}")

        scene_id = str(meta.get("scene_id") or scene_dir.name)
        target_w, target_h = self.resolution

        images: List[torch.Tensor] = []
        poses: List[torch.Tensor] = []
        intrinsics_list: List[torch.Tensor] = []
        input_mask_list: List[bool] = []
        target_mask_list: List[bool] = []
        has_target_gt = True

        for frame_idx, frame in enumerate(frames):
            file_path = frame.get("file_path")
            role = frame.get("role")
            if role is None:
                role = "input" if file_path else "target"
            if role not in ("input", "target"):
                raise ValueError(
                    f"Frame {frame_idx} in {json_path} has invalid role {role!r} "
                    "(expected 'input' or 'target')."
                )

            is_input = role == "input"
            is_target = role == "target"

            pose_arr = np.asarray(frame["transform_matrix"], dtype=np.float32)
            if pose_arr.shape != (4, 4):
                raise ValueError(
                    f"Frame {frame_idx} transform_matrix must be 4x4, got {pose_arr.shape}"
                )

            K = _parse_intrinsics(frame, meta)
            src_w = frame.get("w", frame.get("width", meta.get("w", meta.get("width"))))
            src_h = frame.get("h", frame.get("height", meta.get("h", meta.get("height"))))

            if file_path is not None:
                resolved_img = Path(file_path)
                if not resolved_img.is_absolute():
                    resolved_img = scene_dir / resolved_img
                if not resolved_img.is_file():
                    raise FileNotFoundError(
                        f"Image file for frame {frame_idx} not found: {resolved_img}"
                    )
                img_tensor, K_scaled = self._load_image_and_scale_intrinsics(
                    resolved_img, K, src_w, src_h
                )
            else:
                if is_input:
                    raise ValueError(
                        f"Input frame {frame_idx} in {json_path} must provide a non-null 'file_path'."
                    )
                has_target_gt = False
                img_tensor = torch.zeros(3, target_h, target_w, dtype=torch.float32)
                K_scaled = K.copy()
                if src_w is not None and src_h is not None:
                    if int(src_w) != target_w or int(src_h) != target_h:
                        K_scaled[0, :] *= float(target_w) / float(src_w)
                        K_scaled[1, :] *= float(target_h) / float(src_h)

            images.append(img_tensor)
            poses.append(torch.from_numpy(pose_arr))
            intrinsics_list.append(torch.from_numpy(K_scaled))
            input_mask_list.append(is_input)
            target_mask_list.append(is_target)

        if not any(input_mask_list):
            raise ValueError(f"Scene {json_path} has no input frames.")
        if not any(target_mask_list):
            raise ValueError(f"Scene {json_path} has no target frames.")

        # Load satellite image and alignment metadata.
        sat_meta = meta.get("satellite", {})
        sat_file = sat_meta.get("file_path")
        if not sat_file:
            raise ValueError(f"Missing 'satellite.file_path' in {json_path}")
        sat_path = Path(sat_file)
        if not sat_path.is_absolute():
            sat_path = scene_dir / sat_path
        if not sat_path.is_file():
            raise FileNotFoundError(f"Satellite image not found: {sat_path}")

        sat_img = Image.open(sat_path).convert("RGB")
        sat_res = int(sat_meta.get("resolution", self.sat_resolution))
        if sat_img.size != (sat_res, sat_res):
            sat_img = sat_img.resize((sat_res, sat_res), Image.Resampling.BILINEAR)
        sat_tensor = self.to_normalized_tensor(sat_img).unsqueeze(0)  # (1, 3, H, W)

        sat_ppm = float(sat_meta.get("ppm", 4.0))
        ref_rot = np.asarray(
            sat_meta.get("reference_rotation", DEFAULT_REFERENCE_ROTATION),
            dtype=np.float32,
        )
        ref_trans = np.asarray(
            sat_meta.get("reference_translation", [0.0, 0.0, 0.0]),
            dtype=np.float32,
        )

        return {
            "images": torch.stack(images),
            "poses": torch.stack(poses),
            "intrinsics": torch.stack(intrinsics_list),
            "input_mask": torch.tensor(input_mask_list, dtype=torch.bool),
            "target_mask": torch.tensor(target_mask_list, dtype=torch.bool),
            "has_target_gt": torch.tensor(has_target_gt, dtype=torch.bool),
            "satellite_images": sat_tensor,
            "satellite_ppm": torch.tensor(sat_ppm, dtype=torch.float32),
            "reference_rotation": torch.from_numpy(ref_rot),
            "reference_translation": torch.from_numpy(ref_trans),
            "sample_id": (scene_id,),
        }
