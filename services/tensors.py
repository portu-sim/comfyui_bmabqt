import numpy as np
import torch
from PIL import Image


def pil_to_image_tensor(pil: Image.Image) -> torch.Tensor:
    arr = np.asarray(pil.convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def image_tensor_to_pil(tensor: torch.Tensor, index=0) -> Image.Image:
    arr = tensor[index].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_mask_tensor(pil: Image.Image) -> torch.Tensor:
    arr = np.asarray(pil.convert('L'), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def mask_array_to_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)


def array_to_image_tensor(array: np.ndarray) -> torch.Tensor:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return torch.from_numpy(np.clip(arr, 0.0, 1.0)).unsqueeze(0)


def image_tensor_to_numpy(tensor: torch.Tensor, index=0) -> np.ndarray:
    return tensor[index].detach().cpu().numpy()
