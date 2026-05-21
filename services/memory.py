import gc
import logging

logger = logging.getLogger(__name__)

_UNLOADERS = []


def register_unloader(func):
    if func not in _UNLOADERS:
        _UNLOADERS.append(func)


def torch_gc():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        logger.debug('torch cuda cache cleanup failed', exc_info=True)
    gc.collect()


def soft_empty_cache():
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        torch_gc()


def free_memory_mb():
    try:
        import comfy.model_management as mm
        device = mm.get_torch_device()
        free = mm.get_free_memory(device)
        return int(free / (1024 * 1024))
    except Exception:
        return None


def ensure_memory(required_mb=0, margin_mb=512, unload_local=True, unload_comfy=True):
    required_bytes = int(max(0, required_mb + margin_mb) * 1024 * 1024)
    try:
        import comfy.model_management as mm
        device = mm.get_torch_device()
        free = mm.get_free_memory(device)
        if free >= required_bytes:
            return
        if unload_local:
            unload_service_models()
            mm.soft_empty_cache()
            free = mm.get_free_memory(device)
        if unload_comfy and free < required_bytes and hasattr(mm, 'unload_all_models'):
            mm.unload_all_models()
            mm.soft_empty_cache()
    except Exception:
        logger.debug('ensure_memory fallback cleanup', exc_info=True)
        if unload_local:
            unload_service_models()
        torch_gc()


def free_for_model(memory_required, device):
    try:
        import comfy.model_management as mm
        mm.free_memory(memory_required, device)
    except Exception:
        ensure_memory(int(memory_required / (1024 * 1024)))


def unload_service_models():
    for func in list(_UNLOADERS):
        try:
            func()
        except Exception:
            logger.debug('service model unload failed', exc_info=True)
    torch_gc()


def free_all():
    unload_service_models()
    try:
        import comfy.model_management as mm
        if hasattr(mm, 'unload_all_models'):
            mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        logger.debug('ComfyUI unload_all_models failed', exc_info=True)
    torch_gc()
