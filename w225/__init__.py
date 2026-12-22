"""2.25-bit routed experts for decode (1..8 tokens); prompts keep the 4-bit experts."""
import ctypes
import gc
import os
import struct

import numpy as np
import torch

E, EXPERT, HEAD = 512, 1769472, 1024  # experts, bytes per expert, bit-table bytes per layer
PARTS = (0, 786432, 884736, 1671168)  # W1 codes, W1 scales, W2 codes, W2 scales
_lib = _scratch = None
_loaded = []


def _library():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libnemo_w225.so"))
        _lib.nemo_w225_run.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int, ctypes.c_void_p]
        _lib.nemo_w225_scratch_bytes.restype = ctypes.c_long
    return _lib


class W225Layer:
    def __init__(self, ordinal, device):
        global _scratch
        path = os.environ["NEMO_W225"]
        with open(path, "rb") as f:
            magic, version, layers, experts, mid, lat, group = struct.unpack("<8s6I", f.read(32))
            if (magic, version, layers, experts, mid, lat, group) != (b"CHW25V01", 1, 28, E, 4096, 768, 64):
                raise RuntimeError("Unexpected 2.25-bit expert file")
            f.seek(64 + 64 * ordinal)
            self.ckpt_layer, _, offset, size, q3a, q3b = struct.unpack("<iIQQII", f.read(32))
        if size != HEAD + E * EXPERT or q3a or q3b:
            raise RuntimeError("Unexpected 2.25-bit layer layout")
        data = np.memmap(path, np.uint8, "c", offset + HEAD, E * EXPERT)
        self.blob = torch.from_numpy(data).to(device)
        del data
        with open(path, "rb") as f:
            os.posix_fadvise(f.fileno(), offset, size, os.POSIX_FADV_DONTNEED)
        base = self.blob.data_ptr()
        assert base % 256 == 0
        rows = torch.arange(E, dtype=torch.int64) * EXPERT + base
        self.ptrs = torch.stack([rows + p for p in PARTS]).to(device)
        lib = _library()
        if _scratch is None:
            _scratch = torch.zeros(lib.nemo_w225_scratch_bytes(), dtype=torch.uint8, device=device)

    def run(self, x, weights, ids):
        assert x.dtype == torch.bfloat16 and x.shape[1] == 768 and ids.shape[1] == 10
        x, weights, ids = x.contiguous(), weights.float().contiguous(), ids.to(torch.int32).contiguous()
        out = torch.empty_like(x)
        p = self.ptrs.data_ptr()
        code = _library().nemo_w225_run(
            p, p + 8 * E, p + 16 * E, p + 24 * E, x.data_ptr(), ids.data_ptr(), weights.data_ptr(),
            out.data_ptr(), _scratch.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"2.25-bit expert kernel failed: {code}")
        return out


def attach(method, layer):
    """Load this layer's 2.25-bit experts and check them against its 4-bit ones."""
    device = layer.w13_weight.device
    experts = W225Layer(len(_loaded), device)
    gen = torch.Generator(device).manual_seed(len(_loaded))
    worst = 1.0
    for tokens in (1, 2, 5, 8):
        x = torch.randn(tokens, 768, device=device, generator=gen).to(torch.bfloat16)
        ids = torch.rand(tokens, E, device=device, generator=gen).topk(10).indices.to(torch.int32)
        weights = torch.full((tokens, 10), 0.316, device=device)
        ids[:, 7:], weights[:, 7:] = -1, 0.0
        if tokens > 1:
            ids[1, :7] = ids[0, :7]
        got = experts.run(x, weights, ids)
        want = method.apply(layer, x, weights, ids, None, None)
        worst = min(worst, torch.cosine_similarity(got.float(), want.float(), dim=1).min().item())
        ratio = (got.float().norm() / want.float().norm()).item()
        if not (worst > 0.8 and 0.8 < ratio < 1.25):
            raise RuntimeError(f"2.25-bit experts do not match {layer.layer_name}: cos={worst:.3f} ratio={ratio:.3f}")
    gc.collect()
    held = torch.cuda.memory_reserved() / 2**30
    torch.cuda.empty_cache()
    print(f"[w225] torch {torch.cuda.memory_allocated() / 2**30:.1f} GiB used, reserved {held:.1f} -> "
          f"{torch.cuda.memory_reserved() / 2**30:.1f}", flush=True)
    _loaded.append(layer.layer_name)
    print(f"[w225] {layer.layer_name} <- checkpoint layer {experts.ckpt_layer}, worst cosine {worst:.4f}", flush=True)
    method._w225 = experts
    if len(_loaded) == 28:
        # The host shares this memory: fail inside the engine rather than starve the machine.
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("NEMO_W225_CAP", "0.82")))
