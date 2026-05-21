# ComfyUI BMAB QT

ComfyUI custom nodes and lightweight HTTP APIs for BMAB image utilities.

## Features

- Cache upload/download helpers for external tools.
- Image upscale API using ComfyUI upscale models.
- SAM box mask refinement.
- YOLO face detection using `Bingsu/adetailer` face models.
- YOLO person segmentation using `Bingsu/adetailer` person segmentation models.
- MoGe-2 depth/normal inference with ComfyUI-aware memory cleanup.

The relight proof-of-concept API is intentionally not included as a supported feature.

## Install

Clone this repository into your ComfyUI `custom_nodes` directory.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/YOUR_NAME/comfyui_bmabqt.git
cd comfyui_bmabqt
pip install -r requirements.txt
```

Restart ComfyUI after installing dependencies.

## Models

YOLO and SAM model files are downloaded into this extension's `models/` directory on first use when a known filename is selected.

Default models:

- Face: `face_yolov8n.pt` from `Bingsu/adetailer`
- Person segmentation: `person_yolov8n-seg.pt` from `Bingsu/adetailer`
- SAM: `sam_vit_b_01ec64.pth`
- MoGe: `Ruicheng/moge-2-vits-normal`

MoGe models are downloaded through Hugging Face Hub by the MoGe library.

## Nodes

- `BMAB Cache Load`
- `BMAB Cache Save`
- `BMAB MoGe Depth Normal`
- `BMAB Detect Face`
- `BMAB Detect Person Mask`

## HTTP APIs

All cache-based APIs use `transaction_id` and `image_id` values from the cache endpoints.

- `POST /bmab/cache/upload`
- `POST /bmab/cache/upload-many`
- `GET /bmab/cache/{transaction_id}`
- `GET /bmab/cache/{transaction_id}/{image_id}`
- `POST /bmab/cache/done`
- `POST /bmab/api/upscale`
- `POST /bmab/api/sam`
- `POST /bmab/api/detect`
- `POST /bmab/api/detect-face`
- `POST /bmab/api/detect-person`
- `POST /bmab/api/moge`
- `POST /bmab/api/free`

## Memory Management

The extension reuses ComfyUI memory management where available:

- `comfy.model_management.get_torch_device()`
- `comfy.model_management.get_free_memory()`
- `comfy.model_management.free_memory()`
- `comfy.model_management.soft_empty_cache()`
- `comfy.model_management.unload_all_models()`

Local service models are registered with the existing unloader system in `services/memory.py`, so `/bmab/api/free` clears BMAB models and asks ComfyUI to unload its own models as well.

## Model Size Notes

Approximate download sizes:

- `person_yolov8n-seg.pt`: 6.78 MB
- `person_yolov8s-seg.pt`: 23.9 MB
- `person_yolov8m-seg.pt`: 54.8 MB
- `Ruicheng/moge-2-vits-normal`: 35M parameters
- `Ruicheng/moge-2-vitb-normal`: 419 MB
- `Ruicheng/moge-2-vitl-normal`: 1.32 GB

Runtime VRAM depends on input resolution, dtype, activations, and backend. The implementation estimates model bytes from loaded parameters and buffers, and uses conservative pre-load memory requests.

## License

This repository does not bundle third-party model weights. Check each upstream model license before redistribution.
