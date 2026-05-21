import json

import numpy as np
import torch

from ..services import detect as detect_service
from ..services import detect_person as person_service
from ..services import moge as moge_service
from ..services.models import FACE_MODELS, MOGE_MODELS, PERSON_SEG_MODELS
from ..services.tensors import array_to_image_tensor, image_tensor_to_pil, mask_array_to_tensor


def _combine_masks(masks, height, width):
    if not masks:
        return torch.zeros((1, height, width), dtype=torch.float32)
    combined = np.maximum.reduce(masks).astype(np.float32)
    return mask_array_to_tensor(combined)


class BMABMoGeDepthNormal:

    @classmethod
    def INPUT_TYPES(s):
        return {
            'required': {
                'image': ('IMAGE',),
                'model': (MOGE_MODELS, {'default': 'Ruicheng/moge-2-vits-normal'}),
                'resize': ('INT', {'default': 0, 'min': 0, 'max': 4096, 'step': 64}),
                'resolution_level': ('INT', {'default': 9, 'min': 0, 'max': 9}),
                'num_tokens': ('INT', {'default': 0, 'min': 0, 'max': 12000, 'step': 64}),
                'fov_x': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 180.0, 'step': 0.1}),
                'fp16': (('auto', 'enabled', 'disabled'), {'default': 'auto'}),
            }
        }

    RETURN_TYPES = ('IMAGE', 'IMAGE', 'MASK', 'STRING')
    RETURN_NAMES = ('depth_preview', 'normal', 'valid_mask', 'metadata_json')
    FUNCTION = 'process'
    CATEGORY = 'BMAB/geometry'

    def process(self, image, model, resize, resolution_level, num_tokens, fov_x, fp16):
        pil = image_tensor_to_pil(image)
        result = moge_service.infer(
            pil,
            model_name=model,
            resize=resize,
            resolution_level=resolution_level,
            num_tokens=num_tokens,
            fov_x=fov_x,
            use_fp16=fp16,
        )
        return (
            array_to_image_tensor(result['depth_preview']),
            array_to_image_tensor(result['normal']),
            mask_array_to_tensor(result['mask']),
            moge_service.metadata_json(result['metadata']),
        )


class BMABDetectFace:

    @classmethod
    def INPUT_TYPES(s):
        return {
            'required': {
                'image': ('IMAGE',),
                'model': (FACE_MODELS, {'default': 'face_yolov8n.pt'}),
                'confidence': ('FLOAT', {'default': 0.25, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
                'iou': ('FLOAT', {'default': 0.45, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
                'max_det': ('INT', {'default': 20, 'min': 1, 'max': 100}),
            }
        }

    RETURN_TYPES = ('STRING', 'INT', 'FLOAT', 'FLOAT', 'FLOAT', 'FLOAT')
    RETURN_NAMES = ('faces_json', 'count', 'x1', 'y1', 'x2', 'y2')
    FUNCTION = 'process'
    CATEGORY = 'BMAB/detect'

    def process(self, image, model, confidence, iou, max_det):
        pil = image_tensor_to_pil(image)
        payload = detect_service.predict_faces(pil, model=model, confidence=confidence, iou=iou, max_det=max_det)
        primary = payload.get('primary') or {'box': [0.0, 0.0, 0.0, 0.0]}
        x1, y1, x2, y2 = primary['box']
        return json.dumps(payload, ensure_ascii=False, indent=2), payload['count'], x1, y1, x2, y2


class BMABDetectPersonMask:

    @classmethod
    def INPUT_TYPES(s):
        return {
            'required': {
                'image': ('IMAGE',),
                'model': (PERSON_SEG_MODELS, {'default': 'person_yolov8n-seg.pt'}),
                'confidence': ('FLOAT', {'default': 0.3, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
                'iou': ('FLOAT', {'default': 0.45, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
                'max_det': ('INT', {'default': 20, 'min': 1, 'max': 100}),
                'refine_with_sam': ('BOOLEAN', {'default': False}),
                'sam_model': (('sam_vit_b_01ec64.pth', 'sam_vit_l_0b3195.pth', 'sam_vit_h_4b8939.pth'), {'default': 'sam_vit_b_01ec64.pth'}),
            }
        }

    RETURN_TYPES = ('MASK', 'STRING', 'INT')
    RETURN_NAMES = ('mask', 'people_json', 'count')
    FUNCTION = 'process'
    CATEGORY = 'BMAB/detect'

    def process(self, image, model, confidence, iou, max_det, refine_with_sam, sam_model):
        pil = image_tensor_to_pil(image)
        payload, masks = person_service.predict_people(
            pil,
            model=model,
            confidence=confidence,
            iou=iou,
            max_det=max_det,
            refine_with_sam=refine_with_sam,
            sam_model=sam_model,
        )
        mask = _combine_masks(masks, pil.height, pil.width)
        return mask, person_service.payload_json(payload), payload['count']


NODE_CLASS_MAPPINGS = {
    'BMABMoGeDepthNormal': BMABMoGeDepthNormal,
    'BMABDetectFace': BMABDetectFace,
    'BMABDetectPersonMask': BMABDetectPersonMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    'BMABMoGeDepthNormal': 'BMAB MoGe Depth Normal',
    'BMABDetectFace': 'BMAB Detect Face',
    'BMABDetectPersonMask': 'BMAB Detect Person Mask',
}
