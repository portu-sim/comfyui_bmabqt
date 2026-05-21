import numpy as np
import torch
from PIL import Image

from comfy import model_management
from comfy_extras.chainner_models import model_loading
import comfy.utils
import folder_paths

from . import memory

_upscale_model = None
_upscale_model_name = None


def pil_to_pixels(pil):
    arr = np.array(pil.convert('RGB')).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def pixels_to_pils(pixels):
    result = []
    for image in pixels:
        arr = 255.0 * image.cpu().numpy().squeeze()
        result.append(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
    return result


def unload():
    global _upscale_model, _upscale_model_name
    _upscale_model = None
    _upscale_model_name = None
    memory.soft_empty_cache()
    memory.torch_gc()


memory.register_unloader(unload)


def load_model(model_name):
    global _upscale_model, _upscale_model_name
    if _upscale_model is not None and _upscale_model_name == model_name:
        return _upscale_model
    if _upscale_model is not None:
        unload()
    model_path = folder_paths.get_full_path('upscale_models', model_name)
    if model_path is None:
        raise ValueError(f'upscale model not found: {model_name}')
    memory.ensure_memory(required_mb=2048)
    sd = comfy.utils.load_torch_file(model_path, safe_load=True)
    if 'module.layers.0.residual_group.blocks.0.norm1.weight' in sd:
        sd = comfy.utils.state_dict_prefix_replace(sd, {'module.': ''})
    _upscale_model = model_loading.load_state_dict(sd).eval()
    _upscale_model_name = model_name
    return _upscale_model


def upscale(image, model_name, scale=2, width=0, height=0):
    pixels = pil_to_pixels(image)
    if scale != 0:
        width, height = int(image.width * float(scale)), int(image.height * float(scale))
    width = int(width or image.width)
    height = int(height or image.height)

    upscale_model = load_model(model_name)
    device = model_management.get_torch_device()
    memory_required = model_management.module_size(upscale_model.model)
    memory_required += (512 * 512 * 3) * pixels.element_size() * max(upscale_model.scale, 1.0) * 384.0
    memory_required += pixels.nelement() * pixels.element_size()
    memory.free_for_model(memory_required, device)
    upscale_model.to(device)

    in_img = pixels.movedim(-1, -3).to(device)
    tile = 512
    overlap = 32
    while True:
        try:
            scaled = comfy.utils.tiled_scale(
                in_img,
                lambda a: upscale_model(a),
                tile_x=tile,
                tile_y=tile,
                overlap=overlap,
                upscale_amount=upscale_model.scale,
            )
            break
        except model_management.OOM_EXCEPTION:
            tile //= 2
            if tile < 128:
                raise
    scaled = torch.clamp(scaled.movedim(-3, -1), min=0, max=1.0)
    result = pixels_to_pils(scaled)[0]
    return result.resize((width, height), Image.Resampling.LANCZOS)
