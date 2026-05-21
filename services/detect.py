from . import memory
from .models import model_path

_yolo_models = {}


def predict_device():
    try:
        import comfy.model_management as mm
        device = mm.get_torch_device()
        if str(device) == 'mps':
            return 'mps'
        if str(device).startswith('cuda'):
            return 0
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return 0
        if torch.backends.mps.is_available():
            return 'mps'
    except Exception:
        pass
    return 'cpu'


def unload():
    global _yolo_models
    _yolo_models = {}
    memory.soft_empty_cache()
    memory.torch_gc()


memory.register_unloader(unload)


def get_yolo_model(model):
    model_file = model_path(model)
    if model_file in _yolo_models:
        return _yolo_models[model_file]
    memory.ensure_memory(required_mb=512 if 'face' in model else 1024)
    from ultralytics import YOLO

    yolo = YOLO(model_file)
    _yolo_models[model_file] = yolo
    return yolo


def box_to_face_target(box, width, height):
    x1, y1, x2, y2 = [float(v) for v in box]
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    face_w = max(1.0, x2 - x1)
    face_h = max(1.0, y2 - y1)
    center_uv = [cx / max(width - 1, 1), cy / max(height - 1, 1)]
    return {
        'box': [x1, y1, x2, y2],
        'center_px': [cx, cy],
        'center_uv': center_uv,
        'face_size_px': [face_w, face_h],
        'target': 'face',
        'target_uv': center_uv,
    }


def predict(image, model, confidence):
    memory.ensure_memory(required_mb=1024)
    yolo = get_yolo_model(model)
    pred = yolo(image, conf=confidence, device=predict_device())
    boxes = pred[0].boxes.xyxy.cpu().numpy().tolist()
    confs = pred[0].boxes.conf.tolist()
    return boxes, confs


def predict_faces(image, model='face_yolov8n.pt', confidence=0.25, iou=0.45, max_det=20):
    yolo = get_yolo_model(model)
    results = yolo.predict(
        source=image,
        conf=confidence,
        iou=iou,
        max_det=max_det,
        verbose=False,
        device=predict_device(),
    )
    faces = []
    width, height = image.size
    if results:
        result = results[0]
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            conf = boxes.conf.detach().cpu().numpy()
            cls = boxes.cls.detach().cpu().numpy() if boxes.cls is not None else [0] * len(xyxy)
            for index, box in enumerate(xyxy):
                item = box_to_face_target(box, width, height)
                item.update({
                    'confidence': float(conf[index]),
                    'class_id': int(cls[index]),
                })
                faces.append(item)
    faces.sort(key=lambda item: item['confidence'], reverse=True)
    return {
        'model': model_path(model),
        'image_size': [width, height],
        'count': len(faces),
        'faces': faces,
        'primary': faces[0] if faces else None,
    }
