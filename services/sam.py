import cv2
import numpy as np
from PIL import Image
from . import memory
from .models import model_path

_sam_model = None
_sam_model_name = None


def _model_type(model):
    for name in ('vit_b', 'vit_l', 'vit_h'):
        if name in model:
            return name
    return 'vit_b'


def unload():
    global _sam_model, _sam_model_name
    _sam_model = None
    _sam_model_name = None
    memory.soft_empty_cache()
    memory.torch_gc()


memory.register_unloader(unload)


def get_model(model='sam_vit_b_01ec64.pth'):
    global _sam_model, _sam_model_name
    if _sam_model is not None and _sam_model_name == model:
        return _sam_model
    if _sam_model is not None:
        unload()
    memory.ensure_memory(required_mb=4096)
    from segment_anything import sam_model_registry

    sam = sam_model_registry[_model_type(model)](checkpoint=model_path(model))
    try:
        import comfy.model_management as mm
        device = mm.get_torch_device()
    except Exception:
        device = 'cpu'
    sam.to(device=device)
    sam.eval()
    _sam_model = sam
    _sam_model_name = model
    return _sam_model


def predict_box(pilimg, box, labels=None, coordinates=None, model='sam_vit_b_01ec64.pth'):
    sam = get_model(model)
    from segment_anything import SamPredictor

    predictor = SamPredictor(sam)
    numpy_image = np.array(pilimg.convert('RGB'))
    opencv_image = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
    predictor.set_image(opencv_image)
    x1, y1, x2, y2 = box
    box_arr = np.array([int(x1), int(y1), int(x2), int(y2)])
    if labels is None:
        masks, _scores, _logits = predictor.predict(box=box_arr, multimask_output=False)
    else:
        masks, _scores, _logits = predictor.predict(
            box=box_arr,
            point_labels=np.array(labels),
            point_coords=np.array(coordinates),
            multimask_output=False,
        )
    return Image.fromarray(masks[0])
