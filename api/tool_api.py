from aiohttp import web
from server import PromptServer

from ..services import memory
from ..services.image_cache import load_pil, save_pil
from ..services import detect as detect_service
from ..services import detect_person as person_service
from ..services import moge as moge_service
from ..services import sam as sam_service
from ..services import upscale as upscale_service


def _required(j, *keys):
    missing = [key for key in keys if not j.get(key)]
    if missing:
        raise ValueError(f'missing required fields: {", ".join(missing)}')


@PromptServer.instance.routes.post('/bmab/api/upscale')
async def api_upscale(request):
    try:
        j = await request.json()
        _required(j, 'transaction_id', 'image_id', 'output_id', 'model')
        image = load_pil(j['transaction_id'], j['image_id'])
        result = upscale_service.upscale(
            image,
            j['model'],
            scale=j.get('scale', 2),
            width=j.get('width', 0),
            height=j.get('height', 0),
        )
        save_pil(result, j['transaction_id'], j['output_id'])
        return web.json_response({'image_id': j['output_id'], 'width': result.width, 'height': result.height})
    except Exception as e:
        return web.json_response({'error': str(e)}, status=500)


@PromptServer.instance.routes.post('/bmab/api/sam')
async def api_sam(request):
    try:
        j = await request.json()
        _required(j, 'transaction_id', 'image_id', 'output_id', 'box')
        image = load_pil(j['transaction_id'], j['image_id'])
        mask = sam_service.predict_box(
            image,
            j['box'],
            labels=j.get('labels'),
            coordinates=j.get('coordinates'),
            model=j.get('model', 'sam_vit_b_01ec64.pth'),
        )
        save_pil(mask.convert('RGB'), j['transaction_id'], j['output_id'])
        return web.json_response({'image_id': j['output_id'], 'width': mask.width, 'height': mask.height})
    except Exception as e:
        return web.json_response({'error': str(e)}, status=500)


@PromptServer.instance.routes.post('/bmab/api/detect')
async def api_detect(request):
    try:
        j = await request.json()
        _required(j, 'transaction_id', 'image_id', 'model')
        image = load_pil(j['transaction_id'], j['image_id'])
        boxes, confs = detect_service.predict(image, j['model'], j.get('confidence', 0.3))
        return web.json_response({'boxes': boxes, 'confidence': confs})
    except Exception as e:
        return web.json_response({'error': str(e)}, status=500)


@PromptServer.instance.routes.post('/bmab/api/detect-face')
async def api_detect_face(request):
    try:
        j = await request.json()
        _required(j, 'transaction_id', 'image_id')
        image = load_pil(j['transaction_id'], j['image_id'])
        payload = detect_service.predict_faces(
            image,
            model=j.get('model', 'face_yolov8n.pt'),
            confidence=j.get('confidence', 0.25),
            iou=j.get('iou', 0.45),
            max_det=j.get('max_det', 20),
        )
        return web.json_response(payload)
    except Exception as e:
        return web.json_response({'error': str(e)}, status=500)


@PromptServer.instance.routes.post('/bmab/api/detect-person')
async def api_detect_person(request):
    try:
        j = await request.json()
        _required(j, 'transaction_id', 'image_id', 'output_id')
        image = load_pil(j['transaction_id'], j['image_id'])
        payload, masks = person_service.predict_people(
            image,
            model=j.get('model', 'person_yolov8n-seg.pt'),
            confidence=j.get('confidence', 0.3),
            iou=j.get('iou', 0.45),
            max_det=j.get('max_det', 20),
            refine_with_sam=j.get('refine_with_sam', False),
            sam_model=j.get('sam_model', 'sam_vit_b_01ec64.pth'),
        )
        output_ids = []
        for index, mask in enumerate(masks):
            from PIL import Image
            import numpy as np

            mask_image = Image.fromarray((np.clip(mask, 0, 1) * 255).astype('uint8'), mode='L').convert('RGB')
            output_id = j['output_id'] if len(masks) == 1 else f"{j['output_id']}_{index}"
            save_pil(mask_image, j['transaction_id'], output_id)
            payload['people'][index]['mask_image_id'] = output_id
            output_ids.append(output_id)
        payload['mask_image_ids'] = output_ids
        return web.json_response(payload)
    except Exception as e:
        return web.json_response({'error': str(e)}, status=500)


@PromptServer.instance.routes.post('/bmab/api/moge')
async def api_moge(request):
    try:
        j = await request.json()
        _required(j, 'transaction_id', 'image_id', 'depth_output_id', 'normal_output_id', 'mask_output_id')
        image = load_pil(j['transaction_id'], j['image_id'])
        result = moge_service.infer(
            image,
            model_name=j.get('model', 'Ruicheng/moge-2-vits-normal'),
            resize=j.get('resize', 0),
            resolution_level=j.get('resolution_level', 9),
            num_tokens=j.get('num_tokens', 0),
            fov_x=j.get('fov_x', 0.0),
            use_fp16=j.get('fp16', 'auto'),
        )
        from PIL import Image
        import numpy as np

        depth = Image.fromarray((np.clip(result['depth_preview'], 0, 1) * 255).astype('uint8')).convert('RGB')
        normal = Image.fromarray((np.clip(result['normal'], 0, 1) * 255).astype('uint8')).convert('RGB')
        mask = Image.fromarray((np.clip(result['mask'], 0, 1) * 255).astype('uint8'), mode='L').convert('RGB')
        save_pil(depth, j['transaction_id'], j['depth_output_id'])
        save_pil(normal, j['transaction_id'], j['normal_output_id'])
        save_pil(mask, j['transaction_id'], j['mask_output_id'])
        return web.json_response({
            'depth_image_id': j['depth_output_id'],
            'normal_image_id': j['normal_output_id'],
            'mask_image_id': j['mask_output_id'],
            'metadata': result['metadata'],
        })
    except Exception as e:
        return web.json_response({'error': str(e)}, status=500)


@PromptServer.instance.routes.post('/bmab/api/free')
async def api_free(request):
    memory.free_all()
    return web.json_response({'ok': True})
