import json

import numpy as np
from PIL import Image

from . import memory
from .detect import get_yolo_model, predict_device
from .models import model_path
from .sam import predict_box


def _save_mask_tensor(mask_data, image_size):
    mask = (mask_data > 0.5).astype(np.float32)
    mask_image = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
    if mask_image.size != image_size:
        mask_image = mask_image.resize(image_size, Image.Resampling.LANCZOS)
        mask_image = mask_image.point(lambda p: 255 if p >= 128 else 0)
    return np.asarray(mask_image, dtype=np.float32) / 255.0


def predict_people(
    image,
    model='person_yolov8n-seg.pt',
    confidence=0.3,
    iou=0.45,
    max_det=20,
    class_id=0,
    refine_with_sam=False,
    sam_model='sam_vit_b_01ec64.pth',
):
    memory.ensure_memory(required_mb=1024 if 'yolov8n' in model else 2048)
    yolo = get_yolo_model(model)
    predict_kwargs = {
        'source': image,
        'conf': confidence,
        'iou': iou,
        'max_det': max_det,
        'verbose': False,
        'device': predict_device(),
    }

    results = yolo.predict(**predict_kwargs)
    people = []
    masks_out = []
    width, height = image.size

    if results:
        result = results[0]
        boxes = result.boxes
        masks = result.masks
        if boxes is not None and masks is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            conf = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.ones((len(xyxy),), dtype=np.float32)
            cls = boxes.cls.detach().cpu().numpy() if boxes.cls is not None else np.zeros((len(xyxy),), dtype=np.float32)
            mask_data = masks.data.detach().cpu().numpy()
            order = sorted(range(len(xyxy)), key=lambda idx: float(conf[idx]), reverse=True)
            for source_index in order:
                detected_class_id = int(cls[source_index])
                if detected_class_id != class_id:
                    continue

                x1, y1, x2, y2 = [float(v) for v in xyxy[source_index]]
                mask_source = 'yolo'
                mask_array = _save_mask_tensor(mask_data[source_index], (width, height))

                if refine_with_sam:
                    sam_mask = predict_box(image, [x1, y1, x2, y2], model=sam_model)
                    mask_array = np.asarray(sam_mask.convert('L'), dtype=np.float32) / 255.0
                    mask_source = 'sam'

                item = {
                    'index': len(people),
                    'box': [x1, y1, x2, y2],
                    'confidence': float(conf[source_index]),
                    'class_id': detected_class_id,
                    'mask_source': mask_source,
                }
                people.append(item)
                masks_out.append(mask_array)

    payload = {
        'model': model_path(model),
        'image_size': [width, height],
        'count': len(people),
        'people': people,
    }
    return payload, masks_out


def payload_json(payload):
    return json.dumps(payload, ensure_ascii=False, indent=2)
