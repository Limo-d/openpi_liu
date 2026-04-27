import dataclasses

import einops
import numpy as np

from openpi import transforms as _transforms
from openpi.models import model as _model


def make_own_example() -> dict:
    """Random AC1-style example in the expected repacked format."""
    return {
        "observation/image_global": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/image_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/image_right": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/state": np.random.rand(14),
        "actions": np.random.rand(14),
        "prompt": "close the drawer",
    }


def _parse_image(image) -> np.ndarray:
    """Ensure uint8 HWC."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255.0 * np.clip(image, 0.0, 1.0)).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] in (1, 3) and image.shape[1] > 16:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class LabInputs(_transforms.DataTransformFn):
    """
    AC1 input mapping used for both training and inference.

    Expected keys after repack:
      - observation/image_global
      - observation/image_left
      - observation/image_right
      - observation/state
      - actions (training only)
      - prompt (optional)
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"])
        base_image = _parse_image(data["observation/image_global"])
        left_image = _parse_image(data["observation/image_left"])
        right_image = _parse_image(data["observation/image_right"])

        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, left_image, right_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _model.ModelType.PI0_FAST:
                names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
                images = (base_image, right_image, left_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        prompt = data.get("prompt", data.get("task"))
        if prompt is not None:
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt

        return inputs


@dataclasses.dataclass(frozen=True)
class LabOutputs(_transforms.DataTransformFn):
    """Map model outputs -> AC1 actions."""

    action_dim: int = 14

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}
