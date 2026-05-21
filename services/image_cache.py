from io import BytesIO

from PIL import Image

from .. import cache_store


def load_pil(transaction_id: str, image_id: str) -> Image.Image:
    data = cache_store.get_data(transaction_id, image_id)
    if data is None:
        raise ValueError(f'cache image not found: {transaction_id}/{image_id}')
    return Image.open(BytesIO(data)).convert('RGB')


def save_pil(image: Image.Image, transaction_id: str, image_id: str) -> str:
    buf = BytesIO()
    image.save(buf, format='PNG')
    cache_store.put(buf.getvalue(), transaction_id, image_id)
    return image_id
