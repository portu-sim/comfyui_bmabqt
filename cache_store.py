import time
import threading

_lock = threading.Lock()
_tx_map = {}   # tx -> image_id -> {'data': bytes, 'ts': float}

TTL = 300


def put(data: bytes, tx: str, image_id: str) -> str:
    with _lock:
        _tx_map.setdefault(tx, {})[image_id] = {'data': data, 'ts': time.monotonic()}
    return image_id


def get_data(tx: str, image_id: str):
    with _lock:
        entry = _tx_map.get(tx, {}).get(image_id)
    return entry['data'] if entry else None


def get_tx_images(tx: str):
    with _lock:
        return list(_tx_map.get(tx, {}).keys())


def done(tx: str) -> int:
    with _lock:
        images = _tx_map.pop(tx, {})
    return len(images)


def _evict():
    while True:
        time.sleep(60)
        cutoff = time.monotonic() - TTL
        with _lock:
            for tx in list(_tx_map.keys()):
                images = _tx_map[tx]
                for image_id in list(images.keys()):
                    if images[image_id]['ts'] < cutoff:
                        del images[image_id]
                if not images:
                    del _tx_map[tx]


threading.Thread(target=_evict, daemon=True).start()
