from io import BytesIO

from PIL import Image

from .. import cache_store
from ..services.tensors import image_tensor_to_pil, pil_to_image_tensor


class BMABCacheLoad:

    @classmethod
    def INPUT_TYPES(s):
        return {
            'required': {
                'transaction_id': ('STRING', {'multiline': False}),
                'image_id': ('STRING', {'multiline': False}),
            }
        }

    RETURN_TYPES = ('IMAGE', 'INT', 'INT')
    RETURN_NAMES = ('image', 'width', 'height')
    FUNCTION = 'process'
    CATEGORY = 'BMAB/cache'

    def process(self, transaction_id, image_id):
        data = cache_store.get_data(transaction_id, image_id)
        if data is None:
            raise ValueError(f'image_id not found: {transaction_id}/{image_id}')
        pil = Image.open(BytesIO(data))
        tensor = pil_to_image_tensor(pil)
        return tensor, pil.width, pil.height


class BMABCacheSave:

    @classmethod
    def INPUT_TYPES(s):
        return {
            'required': {
                'images': ('IMAGE',),
                'transaction_id': ('STRING', {'multiline': False}),
                'image_id': ('STRING', {'multiline': False}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = 'process'
    CATEGORY = 'BMAB/cache'
    OUTPUT_NODE = True

    def process(self, images, transaction_id, image_id):
        ids = []
        for i in range(images.shape[0]):
            pil = image_tensor_to_pil(images, i)
            buf = BytesIO()
            pil.save(buf, format='PNG')
            output_id = image_id if images.shape[0] == 1 else f'{image_id}_{i}'
            cache_store.put(buf.getvalue(), transaction_id, output_id)
            ids.append(output_id)
        return {'ui': {'image_ids': ids}}


NODE_CLASS_MAPPINGS = {
    'BMABCacheLoad': BMABCacheLoad,
    'BMABCacheSave': BMABCacheSave,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    'BMABCacheLoad': 'BMAB Cache Load',
    'BMABCacheSave': 'BMAB Cache Save',
}
