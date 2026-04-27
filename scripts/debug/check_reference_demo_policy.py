#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from openpi_client import websocket_client_policy


AC1_FILTER_INDICES = np.array([0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11, 12, 14], dtype=np.int64)
DEFAULT_PROMPT = "AC1 robot, use the left arm to close the storagefurniture."
DEFAULT_DEMO_ROOT = Path(
    "/new_world/cockatiel/TeleIllusion/test_for_root/results/"
    "multidrawer_afe1a599c9e80ad25cf6ecdfddccc1f4_ac1_left_001_drawer_open/"
    "demos/success_data"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline OpenPI policy checks on a reference AC1 demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--demo-root", type=Path, default=DEFAULT_DEMO_ROOT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--indices",
        default="0,20,50,100,150,200,300,400,440,460,480,500,520,540,560,580,600",
        help="Comma-separated frame indices to evaluate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episode_files = sorted(args.demo_root.glob("*.h5"))
    if not episode_files:
        raise SystemExit(f"No demo h5 files found under {args.demo_root}")

    sample_indices = [int(x) for x in args.indices.split(",") if x.strip()]
    demo_file = episode_files[0]
    policy = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)

    print(f"demo_file={demo_file}")
    print(f"server_metadata={policy.get_server_metadata()}")

    with h5py.File(demo_file, "r") as f:
        qpos16 = np.asarray(f["AC1_qpos"])
        pos_target16 = np.asarray(f["AC1_pos_target"])
        img_global = np.asarray(f["center_camera_rgb_image"])
        img_left = np.asarray(f["left_wrist_camera_rgb_image"])
        img_right = np.asarray(f["right_wrist_camera_rgb_image"])

        for idx in sample_indices:
            if idx >= len(qpos16):
                continue

            state14 = qpos16[idx][AC1_FILTER_INDICES].astype(np.float32)
            gt14 = pos_target16[idx][AC1_FILTER_INDICES].astype(np.float32)
            obs = {
                "prompt": args.prompt,
                "observation/state": state14,
                "observation/image_global": img_global[idx],
                "observation/image_left": img_left[idx],
                "observation/image_right": img_right[idx],
            }
            pred14 = np.asarray(policy.infer(obs)["actions"])[0, :14].astype(np.float32)

            print(
                {
                    "idx": idx,
                    "pred_left_grip": round(float(pred14[12]), 4),
                    "gt_left_grip": round(float(gt14[12]), 4),
                    "pred_right_grip": round(float(pred14[13]), 4),
                    "gt_right_grip": round(float(gt14[13]), 4),
                    "left_abs_err": round(float(np.abs(pred14[0:6] - gt14[0:6]).mean()), 4),
                    "right_abs_err": round(float(np.abs(pred14[6:12] - gt14[6:12]).mean()), 4),
                    "pred_vs_state_left": round(float(np.abs(pred14[0:6] - state14[0:6]).mean()), 4),
                    "pred_vs_state_grip": round(float(abs(pred14[12] - state14[12])), 4),
                }
            )


if __name__ == "__main__":
    main()
