import json
import math
import platform

import cv2
import numpy as np
import torch
from PIL import Image

from . import memory

_moge_model = None
_moge_model_name = None
_moge_model_bytes = 0


def _default_device():
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        is_apple_silicon = platform.system() == 'Darwin' and platform.machine() == 'arm64'
        if is_apple_silicon and torch.backends.mps.is_available():
            return torch.device('mps')
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')


def _model_required_mb(model_name):
    if 'vits' in model_name:
        return 2048
    if 'vitb' in model_name:
        return 3072
    return 6144


def module_bytes(model):
    params = sum(p.numel() * p.element_size() for p in model.parameters())
    buffers = sum(b.numel() * b.element_size() for b in model.buffers())
    return params + buffers


def unload():
    global _moge_model, _moge_model_name, _moge_model_bytes
    _moge_model = None
    _moge_model_name = None
    _moge_model_bytes = 0
    memory.soft_empty_cache()
    memory.torch_gc()


memory.register_unloader(unload)


def get_model(model_name):
    global _moge_model, _moge_model_name, _moge_model_bytes
    if _moge_model is not None and _moge_model_name == model_name:
        return _moge_model
    if _moge_model is not None:
        unload()

    memory.ensure_memory(required_mb=_model_required_mb(model_name))
    from moge.model.v2 import MoGeModel

    device = _default_device()
    model = MoGeModel.from_pretrained(model_name).to(device).eval()
    _moge_model_bytes = module_bytes(model)
    _moge_model = model
    _moge_model_name = model_name
    return _moge_model


def resize_rgb(image, resize_to):
    if resize_to is None or resize_to <= 0:
        return image
    width, height = image.size
    scale = resize_to / max(width, height)
    if scale == 1:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def to_image_tensor(image_rgb, device):
    return torch.tensor(image_rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)


def finite_valid_mask(depth, mask=None):
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= mask.astype(bool)
    return valid


def colorize_depth(depth, valid):
    preview = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth[valid], [2, 98])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.nanmin(depth[valid])), float(np.nanmax(depth[valid]))
        normalized = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        preview[valid] = (normalized[valid] * 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(255 - preview, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    colored_rgb[~valid] = 0
    return colored_rgb.astype(np.float32) / 255.0


def normal_to_image(normal):
    normal = np.nan_to_num(normal, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(normal * 0.5 + 0.5, 0, 1).astype(np.float32)


def intrinsics_to_fov_degrees(intrinsics):
    if intrinsics is None or intrinsics.shape != (3, 3):
        return None
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    if fx <= 0 or fy <= 0:
        return None
    return {
        'fov_x': round(math.degrees(2 * math.atan(0.5 / fx)), 4),
        'fov_y': round(math.degrees(2 * math.atan(0.5 / fy)), 4),
    }


def infer(
    image,
    model_name='Ruicheng/moge-2-vits-normal',
    resize=0,
    resolution_level=9,
    num_tokens=0,
    fov_x=0.0,
    use_fp16='auto',
):
    model = get_model(model_name)
    device = next(model.parameters()).device
    pil = resize_rgb(image.convert('RGB'), resize)
    image_rgb = np.asarray(pil)
    image_tensor = to_image_tensor(image_rgb, device)

    if use_fp16 == 'auto':
        fp16 = device.type == 'cuda'
    else:
        fp16 = use_fp16 == 'enabled'

    kwargs = {
        'resolution_level': int(resolution_level),
        'use_fp16': fp16,
    }
    if num_tokens and int(num_tokens) > 0:
        kwargs['num_tokens'] = int(num_tokens)
    if fov_x and float(fov_x) > 0:
        kwargs['fov_x'] = float(fov_x)

    with torch.inference_mode():
        output = model.infer(image_tensor, **kwargs)

    depth = output['depth'].detach().cpu().numpy().astype(np.float32)
    mask = output.get('mask')
    mask_np = mask.detach().cpu().numpy().astype(bool) if mask is not None else None
    valid = finite_valid_mask(depth, mask_np)
    normal = output.get('normal')
    normal_np = normal.detach().cpu().numpy().astype(np.float32) if normal is not None else None
    intrinsics = output.get('intrinsics')
    intrinsics_np = intrinsics.detach().cpu().numpy().astype(np.float32) if intrinsics is not None else None

    depth_preview = colorize_depth(depth, valid)
    normal_image = normal_to_image(normal_np) if normal_np is not None else np.zeros_like(depth_preview)
    metadata = {
        'model': model_name,
        'device': str(device),
        'fp16': fp16,
        'image_shape': list(image_rgb.shape),
        'model_memory_bytes': _moge_model_bytes,
    }
    if intrinsics_np is not None:
        metadata['intrinsics'] = intrinsics_np.tolist()
        fov = intrinsics_to_fov_degrees(intrinsics_np)
        if fov is not None:
            metadata.update(fov)

    return {
        'depth': depth,
        'depth_preview': depth_preview,
        'normal': normal_image,
        'mask': valid.astype(np.float32),
        'metadata': metadata,
    }


def metadata_json(metadata):
    return json.dumps(metadata, ensure_ascii=False, indent=2)
