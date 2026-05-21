import json

from aiohttp import web
from server import PromptServer

from ..cache_store import put, get_data, get_tx_images, done as tx_done


def _image_ids_from_form(data):
    raw = data.get('image_ids', '[]')
    if isinstance(raw, str):
        try:
            ids = json.loads(raw)
        except json.JSONDecodeError:
            ids = [part.strip() for part in raw.split(',') if part.strip()]
    else:
        ids = list(raw)
    return [str(image_id) for image_id in ids]


@PromptServer.instance.routes.post('/bmab/cache/upload')
async def cache_upload(request):
    data = await request.post()
    tx = data.get('transaction_id', '')
    image_id = data.get('image_id', '')
    image_file = data.get('image')
    if not tx or not image_id or image_file is None:
        return web.json_response({'error': 'transaction_id, image_id and image required'}, status=400)
    image_bytes = image_file.file.read()
    put(image_bytes, tx, image_id)
    return web.json_response({'image_id': image_id})


@PromptServer.instance.routes.post('/bmab/cache/upload-many')
async def cache_upload_many(request):
    data = await request.post()
    tx = data.get('transaction_id', '')
    image_ids = _image_ids_from_form(data)
    image_files = data.getall('images', []) if hasattr(data, 'getall') else []
    if not tx or not image_ids or len(image_ids) != len(image_files):
        return web.json_response({'error': 'transaction_id and matching image_ids/images required'}, status=400)
    stored = []
    for image_id, image_file in zip(image_ids, image_files):
        put(image_file.file.read(), tx, image_id)
        stored.append(image_id)
    return web.json_response({'image_ids': stored})


@PromptServer.instance.routes.get('/bmab/cache/{tx_id}')
async def cache_list(request):
    tx_id = request.match_info['tx_id']
    ids = get_tx_images(tx_id)
    return web.json_response({'images': ids})


@PromptServer.instance.routes.get('/bmab/cache/{tx_id}/{image_id}')
async def cache_download(request):
    tx_id = request.match_info['tx_id']
    image_id = request.match_info['image_id']
    data = get_data(tx_id, image_id)
    if data is None:
        return web.Response(status=404)
    return web.Response(body=data, content_type='image/png')


@PromptServer.instance.routes.post('/bmab/cache/done')
async def cache_done(request):
    j = await request.json()
    tx = j.get('transaction_id', '')
    if not tx:
        return web.json_response({'error': 'transaction_id required'}, status=400)
    count = tx_done(tx)
    return web.json_response({'deleted': count})
