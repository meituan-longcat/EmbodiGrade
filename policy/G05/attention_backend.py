"""Select the upstream vision attention branch without changing model weights."""
import json

def configure_vision_attention(backend: str) -> dict:
    if backend not in {"auto", "sdpa"}:
        raise ValueError(f"Unsupported G05 vision attention backend: {backend}")
    from g05.models.g05.qwen35 import vision
    original = vision._flash_attn_backend or "sdpa"
    if backend == "sdpa":
        # This is the exact condition used by upstream's existing SDPA branch.
        # Keep the installed FA4 package and all native model/attention code intact.
        vision._flash_attn_varlen = None
        vision._flash_attn_backend = None
        vision._VISION_FLASH_ATTN_WARNED = True
    receipt = {"requested":backend,"original":original,"selected":vision._flash_attn_backend or "sdpa",
               "native_module":vision.__file__,"native_branch":"Qwen3_5VisionAttention._attend_spatial",
               "native_sdpa_branch_selected":vision._flash_attn_varlen is None,
               "native_source_modified":False}
    print("G05_VISION_ATTENTION_BACKEND "+json.dumps(receipt),flush=True)
    return receipt
