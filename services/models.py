import os
from pathlib import Path

import torch

MODEL_DIR = Path(__file__).resolve().parents[1] / 'models'

MODEL_URLS = {
    'sam_vit_b_01ec64.pth': 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth',
    'sam_vit_l_0b3195.pth': 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth',
    'sam_vit_h_4b8939.pth': 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth',
    'face_yolov8n.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n.pt',
    'face_yolov8n_v2.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n_v2.pt',
    'face_yolov8m.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt',
    'face_yolov8s.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8s.pt',
    'hand_yolov8n.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8n.pt',
    'hand_yolov8s.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8s.pt',
    'person_yolov8m-seg.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/person_yolov8m-seg.pt',
    'person_yolov8n-seg.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/person_yolov8n-seg.pt',
    'person_yolov8s-seg.pt': 'https://huggingface.co/Bingsu/adetailer/resolve/main/person_yolov8s-seg.pt',
    'bmab_face_nm_yolov8n.pt': 'https://huggingface.co/portu-sim/bmab/resolve/main/bmab_face_nm_yolov8n.pt',
    'bmab_face_sm_yolov8n.pt': 'https://huggingface.co/portu-sim/bmab/resolve/main/bmab_face_sm_yolov8n.pt',
    'bmab_hand_yolov8n.pt': 'https://huggingface.co/portu-sim/bmab/resolve/main/bmab_hand_yolov8n.pt',
}

FACE_MODELS = (
    'face_yolov8n.pt',
    'face_yolov8n_v2.pt',
    'face_yolov8s.pt',
    'face_yolov8m.pt',
)

PERSON_SEG_MODELS = (
    'person_yolov8n-seg.pt',
    'person_yolov8s-seg.pt',
    'person_yolov8m-seg.pt',
)

MOGE_MODELS = (
    'Ruicheng/moge-2-vits-normal',
    'Ruicheng/moge-2-vitb-normal',
    'Ruicheng/moge-2-vitl-normal',
    'Ruicheng/moge-2-vitl',
)


def model_path(filename: str) -> str:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / os.path.basename(filename)
    if not path.exists() and path.name in MODEL_URLS:
        torch.hub.download_url_to_file(MODEL_URLS[path.name], str(path), progress=True)
    return str(path)
