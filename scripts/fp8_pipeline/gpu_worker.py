"""Process-isolated GPU encoder (`spawn` + `SharedMemory`) to eliminate Python GIL contention.

Running ~20-30 I/O, PIL-decode, shard-packing, and upload threads inside the same Python process
as the GPU encoder starves launch-heavy models (notably Qwen3.5 GatedDeltaNet / Triton kernels)
on the GIL, cutting A100 throughput in half.

`ProcessIsolatedFP8Encoder` moves `UnifiedFP8Encoder` into a dedicated single-threaded `spawn`
worker process with zero background Python threads. RGB uint8 inputs and FP8 uint8 outputs are
exchanged via lock-free double-buffered `multiprocessing.shared_memory.SharedMemory` slots so the
GPU process runs with zero GIL contention and near-zero inter-batch stalls.
"""

from __future__ import annotations

import gc
import importlib
import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np

from .config import PipelineConfig
from .encoders import (
    EncodedBatchItem,
    UnifiedFP8Encoder,
    load_torch_compile_cache,
    save_torch_compile_cache,
)
from .fp8 import FP8TensorPayload
from .models import ModelsManifest
from .pca import require_dino_pca

logger = logging.getLogger(__name__)

# Upper-bound per-sample payload sizes used to size SharedMemory slots safely.
_MAX_512_PIXELS = 672 * 448
_MAX_1024_PIXELS = 1344 * 896
_MAX_512_OUT_BYTES_PER_SAMPLE = 320 * 1024  # latent(136K) + dino(68K) + text(64K) + headroom
_MAX_1024_OUT_BYTES_PER_SAMPLE = 1280 * 1024  # latent(544K) + opt dino(272K) + text(128K)


@dataclass
class PendingGPUBatch:
    """Handle for one in-flight micro-batch submitted to `ProcessIsolatedFP8Encoder`."""

    req_id: int
    slot_idx: int
    batch_size: int


def _resolve_factory(dotted: str) -> Any:
    """Import `module.path:attr` callable inside a spawned worker process."""
    mod_name, attr_name = dotted.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def _pack_items_to_shm(
    items: list[EncodedBatchItem],
    out_slot_mv: memoryview,
    return_debug: bool,
) -> tuple[bool, list[tuple[Any, ...]]]:
    """Copy FP8 uint8 payloads into a SharedMemory output slot (falling back inline if larger)."""
    total_needed = 0
    for it in items:
        total_needed += len(it.latent.raw_bytes) + len(it.text_emb.raw_bytes)
        if it.dino_pca is not None:
            total_needed += len(it.dino_pca.raw_bytes)

    use_shm = total_needed <= len(out_slot_mv)
    offset = 0
    metas: list[tuple[Any, ...]] = []
    for it in items:
        lat_b = it.latent.raw_bytes
        lat_n = len(lat_b)
        if use_shm:
            if lat_n:
                out_slot_mv[offset : offset + lat_n] = lat_b
            lat_ref: Any = (offset, lat_n)
            offset += lat_n
        else:
            lat_ref = lat_b

        dino_meta: tuple[Any, ...] | None = None
        if it.dino_pca is not None:
            dino_b = it.dino_pca.raw_bytes
            dino_n = len(dino_b)
            if use_shm:
                if dino_n:
                    out_slot_mv[offset : offset + dino_n] = dino_b
                dino_ref: Any = (offset, dino_n)
                offset += dino_n
            else:
                dino_ref = dino_b
            dino_meta = (dino_ref, it.dino_pca.shape, it.dino_pca.scale)

        txt_b = it.text_emb.raw_bytes
        txt_n = len(txt_b)
        if use_shm:
            if txt_n:
                out_slot_mv[offset : offset + txt_n] = txt_b
            txt_ref: Any = (offset, txt_n)
            offset += txt_n
        else:
            txt_ref = txt_b

        dbg: tuple[Any, Any, Any] | None = None
        if return_debug:
            dbg = (
                it.debug_latent_f32.numpy() if it.debug_latent_f32 is not None else None,
                it.debug_dino_f32.numpy() if it.debug_dino_f32 is not None else None,
                it.debug_text_f32.numpy() if it.debug_text_f32 is not None else None,
            )

        metas.append(
            (
                lat_ref,
                it.latent.shape,
                it.latent.scale,
                dino_meta,
                txt_ref,
                it.text_emb.shape,
                it.text_emb.scale,
                it.caption_len,
                dbg,
            )
        )
    return use_shm, metas


def _unpack_items_from_shm(
    use_shm: bool,
    metas: list[tuple[Any, ...]],
    out_slot_mv: memoryview,
) -> list[EncodedBatchItem]:
    """Reconstruct `EncodedBatchItem` list from a SharedMemory output slot (or inline bytes)."""
    import torch

    items: list[EncodedBatchItem] = []
    for (
        lat_ref,
        lat_shape,
        lat_scale,
        dino_meta,
        txt_ref,
        txt_shape,
        txt_scale,
        caption_len,
        dbg,
    ) in metas:
        if use_shm:
            l_off, l_len = lat_ref
            lat_bytes = bytes(out_slot_mv[l_off : l_off + l_len]) if l_len else b""
        else:
            lat_bytes = lat_ref

        dino_payload: FP8TensorPayload | None = None
        if dino_meta is not None:
            d_ref, d_shape, d_scale = dino_meta
            if use_shm:
                d_off, d_len = d_ref
                dino_bytes = bytes(out_slot_mv[d_off : d_off + d_len]) if d_len else b""
            else:
                dino_bytes = d_ref
            dino_payload = FP8TensorPayload(raw_bytes=dino_bytes, shape=d_shape, scale=d_scale)

        if use_shm:
            t_off, t_len = txt_ref
            txt_bytes = bytes(out_slot_mv[t_off : t_off + t_len]) if t_len else b""
        else:
            txt_bytes = txt_ref

        dbg_lat = None
        dbg_dino = None
        dbg_txt = None
        if dbg is not None:
            dl, dd, dt = dbg
            dbg_lat = torch.from_numpy(dl) if dl is not None else None
            dbg_dino = torch.from_numpy(dd) if dd is not None else None
            dbg_txt = torch.from_numpy(dt) if dt is not None else None

        items.append(
            EncodedBatchItem(
                latent=FP8TensorPayload(raw_bytes=lat_bytes, shape=lat_shape, scale=lat_scale),
                dino_pca=dino_payload,
                text_emb=FP8TensorPayload(raw_bytes=txt_bytes, shape=txt_shape, scale=txt_scale),
                caption_len=int(caption_len),
                debug_latent_f32=dbg_lat,
                debug_dino_f32=dbg_dino,
                debug_text_f32=dbg_txt,
            )
        )
    return items


def _gpu_worker_main(
    cfg: PipelineConfig,
    manifest_path: str | None,
    device: str,
    shm_in_name: str,
    shm_out_name: str,
    in_slot_bytes: int,
    out_slot_bytes: int,
    req_conn: Any,
    resp_conn: Any,
    worker_encoder_factory: str | None,
    extra_sys_paths: list[str],
    compile_cache_path: str | None = None,
) -> None:
    """Dedicated single-threaded GPU worker process entrypoint (zero GIL contention)."""
    # Let only the parent process handle Ctrl+C so graceful shutdown & state.db sync run cleanly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    for p in extra_sys_paths:
        if p and p not in sys.path:
            sys.path.insert(0, p)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    shm_in: shared_memory.SharedMemory | None = None
    shm_out: shared_memory.SharedMemory | None = None
    in_mv: memoryview | None = None
    out_mv: memoryview | None = None
    registered_ptrs: list[int] = []
    shm_out_pinned = False
    encoder: Any | None = None
    cache_path_obj = Path(compile_cache_path) if compile_cache_path else None
    cache_saved_once = False

    def _try_pin_shm(mv: memoryview) -> int | None:
        """Pin a SharedMemory buffer with CUDA (`cudaHostRegisterPortable`) for direct DMA."""
        try:
            import torch

            if device != "cuda" or not torch.cuda.is_available():
                return None
            arr = np.ndarray((len(mv),), dtype=np.uint8, buffer=mv)
            ptr = int(arr.ctypes.data)
            nbytes = int(arr.nbytes)
            del arr
            if ptr == 0 or nbytes == 0:
                return None
            rc = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 1)
            if int(rc) == 0:
                return ptr
            logger.debug("cudaHostRegister returned %s; falling back to staged copies.", rc)
        except Exception as exc:
            logger.debug("cudaHostRegister unavailable (%s); falling back to staged copies.", exc)
        return None

    try:
        shm_in = shared_memory.SharedMemory(name=shm_in_name)
        shm_out = shared_memory.SharedMemory(name=shm_out_name)
        in_mv = shm_in.buf
        out_mv = shm_out.buf
        assert in_mv is not None and out_mv is not None

        if cache_path_obj is not None and worker_encoder_factory is None:
            load_torch_compile_cache(cache_path_obj)

        if worker_encoder_factory is not None:
            factory = _resolve_factory(worker_encoder_factory)
            encoder = factory(cfg, device)
        else:
            assert manifest_path is not None
            manifest = ModelsManifest.load(Path(manifest_path))
            pca = require_dino_pca(cfg.pca_path)
            encoder = UnifiedFP8Encoder(manifest=manifest, pca=pca, cfg=cfg, device=device)

        # Pin SharedMemory segments AFTER CUDA context init for direct H2D & D2H DMA.
        if device == "cuda":
            in_ptr = _try_pin_shm(in_mv)
            if in_ptr is not None:
                registered_ptrs.append(in_ptr)
            out_ptr = _try_pin_shm(out_mv)
            if out_ptr is not None:
                registered_ptrs.append(out_ptr)
                shm_out_pinned = True
            if registered_ptrs:
                logger.info(
                    "GPU worker pinned SharedMemory via cudaHostRegister (in=%s, out=%s)",
                    in_ptr is not None,
                    shm_out_pinned,
                )

        eff_512 = (
            int(encoder.effective_batch_size(512))
            if hasattr(encoder, "effective_batch_size")
            else int(cfg.runtime.batch_size_512)
        )
        eff_1024 = (
            int(encoder.effective_batch_size(1024))
            if hasattr(encoder, "effective_batch_size")
            else int(cfg.runtime.batch_size_1024)
        )
        peak_gb = float(encoder.peak_vram_gb()) if hasattr(encoder, "peak_vram_gb") else 0.0
        resp_conn.send(("READY", eff_512, eff_1024, peak_gb))

        while True:
            msg = req_conn.recv()
            if msg is None or msg[0] == "CLOSE":
                break
            if msg[0] == "SAVE_COMPILE_CACHE":
                ok = (
                    save_torch_compile_cache(cache_path_obj)
                    if cache_path_obj is not None
                    else False
                )
                if ok:
                    cache_saved_once = True
                resp_conn.send(("CACHE_SAVED", bool(ok)))
                continue
            if msg[0] != "ENCODE":
                raise ValueError(f"Unknown GPU worker message tag: {msg[0]!r}")

            (
                _,
                req_id,
                slot_idx,
                shape_bhwc,
                inline_rgb,
                prompts,
                resolution_tier,
                max_text_len,
                encode_dino,
                return_debug,
            ) = msg

            in_slice_mv: memoryview | None = None
            out_slot_mv: memoryview | None = None
            rgb_arr: Any = None
            try:
                if inline_rgb is not None:
                    rgb_arr = inline_rgb
                else:
                    b, h, w, c = shape_bhwc
                    nbytes = int(b) * int(h) * int(w) * int(c)
                    base = slot_idx * in_slot_bytes
                    in_slice_mv = in_mv[base : base + nbytes]
                    rgb_arr = np.ndarray(
                        shape=(b, h, w, c),
                        dtype=np.uint8,
                        buffer=in_slice_mv,
                    )

                out_base = slot_idx * out_slot_bytes
                out_slot_mv = out_mv[out_base : out_base + out_slot_bytes]
                direct_res: tuple[bool, list[tuple[Any, ...]]] | None = None
                if (
                    not return_debug
                    and shm_out_pinned
                    and hasattr(encoder, "encode_batch_into_shm")
                ):
                    direct_res = encoder.encode_batch_into_shm(
                        rgb_batch_u8=rgb_arr,
                        prompts=prompts,
                        resolution_tier=resolution_tier,
                        max_text_len=max_text_len,
                        out_slot_mv=out_slot_mv,
                        encode_dino=encode_dino,
                        out_slot_pinned=True,
                    )
                if direct_res is not None:
                    use_shm, metas = direct_res
                else:
                    items = encoder.encode_batch(
                        rgb_batch_u8=rgb_arr,
                        prompts=prompts,
                        resolution_tier=resolution_tier,
                        max_text_len=max_text_len,
                        encode_dino=encode_dino,
                        return_debug=return_debug,
                    )
                    use_shm, metas = _pack_items_to_shm(
                        items, out_slot_mv, return_debug=return_debug
                    )
                    del items

                eff_512 = (
                    int(encoder.effective_batch_size(512))
                    if hasattr(encoder, "effective_batch_size")
                    else int(cfg.runtime.batch_size_512)
                )
                eff_1024 = (
                    int(encoder.effective_batch_size(1024))
                    if hasattr(encoder, "effective_batch_size")
                    else int(cfg.runtime.batch_size_1024)
                )
                peak_gb = float(encoder.peak_vram_gb()) if hasattr(encoder, "peak_vram_gb") else 0.0
                resp_conn.send(
                    ("RESULT", req_id, slot_idx, use_shm, metas, eff_512, eff_1024, peak_gb)
                )
            except BaseException as exc:
                resp_conn.send(
                    (
                        "ERROR",
                        req_id,
                        type(exc).__name__,
                        str(exc),
                        traceback.format_exc(),
                    )
                )
            finally:
                rgb_arr = None
                if out_slot_mv is not None:
                    out_slot_mv.release()
                if in_slice_mv is not None:
                    in_slice_mv.release()
    except BaseException as exc:
        try:
            resp_conn.send(
                (
                    "ERROR",
                    None,
                    type(exc).__name__,
                    str(exc),
                    traceback.format_exc(),
                )
            )
        except Exception:
            pass
    finally:
        if (
            cache_path_obj is not None
            and not cache_saved_once
            and encoder is not None
            and worker_encoder_factory is None
        ):
            save_torch_compile_cache(cache_path_obj)
        final_peak = 0.0
        if encoder is not None and hasattr(encoder, "close"):
            try:
                final_peak = float(encoder.close())
            except Exception:
                pass
        try:
            resp_conn.send(("CLOSED", final_peak))
        except Exception:
            pass
        if registered_ptrs:
            try:
                import torch

                if torch.cuda.is_available():
                    cudart = torch.cuda.cudart()
                    for ptr in registered_ptrs:
                        try:
                            cudart.cudaHostUnregister(ptr)
                        except Exception:
                            pass
            except Exception:
                pass
            registered_ptrs.clear()
        if in_mv is not None:
            try:
                in_mv.release()
            except Exception:
                pass
            in_mv = None
        if out_mv is not None:
            try:
                out_mv.release()
            except Exception:
                pass
            out_mv = None
        gc.collect()
        if shm_in is not None:
            try:
                shm_in.close()
            except Exception:
                pass
        if shm_out is not None:
            try:
                shm_out.close()
            except Exception:
                pass
        try:
            req_conn.close()
        except Exception:
            pass
        try:
            resp_conn.close()
        except Exception:
            pass


class ProcessIsolatedFP8Encoder:
    """Drop-in `UnifiedFP8Encoder` proxy backed by a dedicated single-threaded `spawn` GPU process.

    Provides both synchronous `encode_batch(...)` and pipelined `submit_batch(...)` /
    `collect_batch(...)` with `num_slots=2` SharedMemory double buffering so the GPU process
    executes back-to-back batches with zero GIL contention from parent I/O/decode/upload threads.
    """

    def __init__(
        self,
        manifest: ModelsManifest | None,
        cfg: PipelineConfig,
        device: str = "cuda",
        *,
        num_slots: int = 2,
        worker_encoder_factory: str | None = None,
        extra_sys_paths: list[str] | None = None,
        startup_timeout_sec: float = 300.0,
        compile_cache_path: Path | None = None,
        defer_ready: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.max_in_flight = max(1, int(num_slots))
        self._effective_bs_512 = max(1, int(cfg.runtime.batch_size_512))
        self._effective_bs_1024 = max(1, int(cfg.runtime.batch_size_1024))
        self._peak_vram_gb = 0.0
        self._closed = False
        self._ready = False
        self._startup_timeout_sec = float(startup_timeout_sec)
        self._compile_cache_path = Path(compile_cache_path) if compile_cache_path else None
        self._next_req_id = 0
        self._free_slots: deque[int] = deque(range(self.max_in_flight))
        self._pending_results: dict[int, tuple[Any, ...]] = {}

        self._tokenizer_dir = manifest.text_encoder.local_dir if manifest is not None else None
        self._tokenizer_lock = threading.Lock()
        self.tokenizer: Any | None = None

        bs_512 = max(1, int(cfg.runtime.batch_size_512))
        bs_1024 = max(1, int(cfg.runtime.batch_size_1024))
        self._in_slot_bytes = max(
            bs_512 * _MAX_512_PIXELS * 3,
            bs_1024 * _MAX_1024_PIXELS * 3,
            4 * 1024 * 1024,
        )
        self._out_slot_bytes = max(
            bs_512 * _MAX_512_OUT_BYTES_PER_SAMPLE,
            bs_1024 * _MAX_1024_OUT_BYTES_PER_SAMPLE,
            16 * 1024 * 1024,
        )

        self._shm_in: shared_memory.SharedMemory | None = None
        self._shm_out: shared_memory.SharedMemory | None = None
        self._req_parent: Any | None = None
        self._resp_parent: Any | None = None
        self._proc: Any | None = None

        ctx = mp.get_context("spawn")
        req_child = None
        resp_child = None
        try:
            self._shm_in = shared_memory.SharedMemory(
                create=True, size=self.max_in_flight * self._in_slot_bytes
            )
            self._shm_out = shared_memory.SharedMemory(
                create=True, size=self.max_in_flight * self._out_slot_bytes
            )
            req_child, self._req_parent = ctx.Pipe(duplex=False)
            self._resp_parent, resp_child = ctx.Pipe(duplex=False)

            scripts_dir = str(Path(__file__).resolve().parent.parent)
            worker_paths = [scripts_dir] + list(extra_sys_paths or [])
            manifest_path = (
                str(cfg.models_manifest_path) if worker_encoder_factory is None else None
            )
            self._proc = ctx.Process(
                target=_gpu_worker_main,
                name="fp8-gpu-worker",
                args=(
                    cfg,
                    manifest_path,
                    device,
                    self._shm_in.name,
                    self._shm_out.name,
                    self._in_slot_bytes,
                    self._out_slot_bytes,
                    req_child,
                    resp_child,
                    worker_encoder_factory,
                    worker_paths,
                    str(self._compile_cache_path) if self._compile_cache_path is not None else None,
                ),
                daemon=False,
            )
            self._proc.start()
            req_child.close()
            resp_child.close()
            req_child = None
            resp_child = None

            if not defer_ready:
                self.wait_ready(timeout_sec=self._startup_timeout_sec)
        except BaseException:
            for c in (req_child, resp_child):
                if c is not None:
                    try:
                        c.close()
                    except Exception:
                        pass
            self.close()
            raise

    def _recv_response(self, timeout_sec: float | None = None) -> tuple[Any, ...]:
        """Receive next response from GPU worker while detecting unexpected worker exit."""
        assert self._resp_parent is not None
        deadline = None if timeout_sec is None else (time.monotonic() + float(timeout_sec))
        while True:
            if self._resp_parent.poll(0.5):
                return tuple(self._resp_parent.recv())
            if self._proc is not None and not self._proc.is_alive():
                if self._resp_parent.poll(0.05):
                    return tuple(self._resp_parent.recv())
                raise RuntimeError(
                    f"Isolated GPU worker process exited unexpectedly "
                    f"(exitcode={self._proc.exitcode})."
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting {timeout_sec:.1f}s for isolated GPU worker response."
                )

    def wait_ready(self, timeout_sec: float | None = None) -> None:
        """Block until the spawned GPU worker finishes model loading (idempotent)."""
        if self._ready:
            return
        if self._closed:
            raise RuntimeError("ProcessIsolatedFP8Encoder is closed.")
        use_timeout = self._startup_timeout_sec if timeout_sec is None else float(timeout_sec)
        ready = self._recv_response(timeout_sec=use_timeout)
        if ready[0] == "ERROR":
            _, _, exc_type, exc_msg, tb = ready
            raise RuntimeError(
                f"Isolated GPU worker failed during startup ({exc_type}: {exc_msg})\n{tb}"
            )
        if ready[0] != "READY":
            raise RuntimeError(f"Unexpected startup reply from GPU worker: {ready[0]!r}")
        _, eff_512, eff_1024, peak_gb = ready
        self._effective_bs_512 = int(eff_512)
        self._effective_bs_1024 = int(eff_1024)
        self._peak_vram_gb = float(peak_gb)
        self._ready = True
        logger.info(
            "ProcessIsolatedFP8Encoder started (pid=%s, slots=%d, shm_in=%.1f MB, "
            "shm_out=%.1f MB, peak_vram=%.2f GB)",
            self._proc.pid if self._proc is not None else -1,
            self.max_in_flight,
            (self.max_in_flight * self._in_slot_bytes) / (1024**2),
            (self.max_in_flight * self._out_slot_bytes) / (1024**2),
            self._peak_vram_gb,
        )

    def save_compile_cache(self, timeout_sec: float = 60.0) -> bool:
        """Ask the idle GPU worker to serialize TorchInductor cache artifacts to disk."""
        if self._closed or self._compile_cache_path is None:
            return False
        self.wait_ready()
        assert self._req_parent is not None
        self._req_parent.send(("SAVE_COMPILE_CACHE",))
        while True:
            msg = self._recv_response(timeout_sec=timeout_sec)
            if msg[0] == "CACHE_SAVED":
                return bool(msg[1])
            if msg[0] == "RESULT":
                self._pending_results[int(msg[1])] = msg
                continue
            if msg[0] == "ERROR":
                _, _, exc_type, exc_msg, tb = msg
                logger.warning("SAVE_COMPILE_CACHE error (%s: %s)\n%s", exc_type, exc_msg, tb)
                return False
            return False

    def clone_tokenizer(self) -> Any:
        """Create an independent CPU tokenizer for `_PrefetchProducer` without touching CUDA."""
        if self._tokenizer_dir is None:
            raise RuntimeError("No text_encoder local_dir configured for clone_tokenizer().")
        from transformers import AutoTokenizer

        with self._tokenizer_lock:
            tok = AutoTokenizer.from_pretrained(self._tokenizer_dir)
            tok.padding_side = "right"
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
        return tok

    def effective_batch_size(self, resolution_tier: int) -> int:
        """Return latest active micro-batch size reported by the GPU worker after OOM backoff."""
        if resolution_tier >= 1024:
            return self._effective_bs_1024
        return self._effective_bs_512

    def peak_vram_gb(self) -> float:
        """Return latest peak CUDA allocated VRAM in GiB reported by the GPU worker."""
        return self._peak_vram_gb

    def submit_batch(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        resolution_tier: int,
        max_text_len: int,
        encode_dino: bool | None = None,
        return_debug: bool = False,
    ) -> PendingGPUBatch:
        """Copy RGB batch into a free SharedMemory slot and dispatch asynchronously to GPU."""
        if self._closed:
            raise RuntimeError("ProcessIsolatedFP8Encoder is closed.")
        if not self._ready:
            self.wait_ready()
        b = int(rgb_batch_u8.shape[0])
        if len(prompts) != b:
            raise ValueError(f"Batch mismatch: {b} images vs {len(prompts)} prompts")
        if not self._free_slots:
            raise RuntimeError(
                f"No free SharedMemory slots (max_in_flight={self.max_in_flight}); "
                "call collect_batch() before submitting another batch."
            )
        slot_idx = self._free_slots.popleft()
        req_id = self._next_req_id
        self._next_req_id += 1

        rgb_contig = np.ascontiguousarray(rgb_batch_u8, dtype=np.uint8)
        nbytes = int(rgb_contig.nbytes)
        inline_rgb: np.ndarray | None = None
        if b > 0:
            if nbytes <= self._in_slot_bytes:
                assert self._shm_in is not None and self._shm_in.buf is not None
                base = slot_idx * self._in_slot_bytes
                in_slice = self._shm_in.buf[base : base + nbytes]
                try:
                    dst = np.ndarray(
                        shape=rgb_contig.shape,
                        dtype=np.uint8,
                        buffer=in_slice,
                    )
                    np.copyto(dst, rgb_contig)
                    del dst
                finally:
                    in_slice.release()
            else:
                inline_rgb = rgb_contig

        assert self._req_parent is not None
        try:
            self._req_parent.send(
                (
                    "ENCODE",
                    req_id,
                    slot_idx,
                    tuple(int(d) for d in rgb_contig.shape),
                    inline_rgb,
                    list(prompts),
                    int(resolution_tier),
                    int(max_text_len),
                    encode_dino,
                    bool(return_debug),
                )
            )
        except BaseException:
            self._free_slots.append(slot_idx)
            raise
        return PendingGPUBatch(req_id=req_id, slot_idx=slot_idx, batch_size=b)

    def collect_batch(self, pending: PendingGPUBatch) -> list[EncodedBatchItem]:
        """Wait for a submitted batch, unpack outputs from SharedMemory, and release its slot."""
        try:
            while pending.req_id not in self._pending_results:
                msg = self._recv_response()
                if msg[0] == "ERROR":
                    _, err_req_id, exc_type, exc_msg, tb = msg
                    raise RuntimeError(
                        f"Isolated GPU worker error on req={err_req_id} "
                        f"({exc_type}: {exc_msg})\n{tb}"
                    )
                if msg[0] != "RESULT":
                    raise RuntimeError(f"Unexpected GPU worker reply: {msg[0]!r}")
                self._pending_results[int(msg[1])] = msg

            msg = self._pending_results.pop(pending.req_id)
            _, _, slot_idx, use_shm, metas, eff_512, eff_1024, peak_gb = msg
            self._effective_bs_512 = int(eff_512)
            self._effective_bs_1024 = int(eff_1024)
            self._peak_vram_gb = max(self._peak_vram_gb, float(peak_gb))

            assert self._shm_out is not None and self._shm_out.buf is not None
            out_base = int(slot_idx) * self._out_slot_bytes
            out_slot_mv = self._shm_out.buf[out_base : out_base + self._out_slot_bytes]
            try:
                return _unpack_items_from_shm(
                    use_shm=bool(use_shm), metas=metas, out_slot_mv=out_slot_mv
                )
            finally:
                out_slot_mv.release()
        finally:
            self._free_slots.append(pending.slot_idx)

    def encode_batch(
        self,
        rgb_batch_u8: np.ndarray,
        prompts: list[str],
        resolution_tier: int,
        max_text_len: int,
        encode_dino: bool | None = None,
        return_debug: bool = False,
    ) -> list[EncodedBatchItem]:
        """Synchronous drop-in equivalent of `UnifiedFP8Encoder.encode_batch`."""
        if int(rgb_batch_u8.shape[0]) == 0:
            return []
        pending = self.submit_batch(
            rgb_batch_u8=rgb_batch_u8,
            prompts=prompts,
            resolution_tier=resolution_tier,
            max_text_len=max_text_len,
            encode_dino=encode_dino,
            return_debug=return_debug,
        )
        return self.collect_batch(pending)

    def close(self) -> float:
        """Gracefully shut down the GPU worker process and unlink all SharedMemory segments."""
        if self._closed:
            return self._peak_vram_gb
        self._closed = True

        if self._req_parent is not None:
            try:
                if self._proc is not None and self._proc.is_alive():
                    self._req_parent.send(("CLOSE",))
            except Exception:
                pass

        if self._resp_parent is not None and self._proc is not None:
            deadline = time.monotonic() + 15.0
            try:
                while time.monotonic() < deadline:
                    if self._resp_parent.poll(0.2):
                        msg = self._resp_parent.recv()
                        if isinstance(msg, tuple) and msg and msg[0] == "CLOSED":
                            self._peak_vram_gb = max(self._peak_vram_gb, float(msg[1]))
                            break
                    elif not self._proc.is_alive():
                        break
            except Exception:
                pass

        if self._proc is not None:
            self._proc.join(timeout=10.0)
            if self._proc.is_alive():
                logger.warning(
                    "Terminating unresponsive GPU worker process (pid=%s).", self._proc.pid
                )
                self._proc.terminate()
                self._proc.join(timeout=5.0)
            self._proc = None

        for conn in (self._req_parent, self._resp_parent):
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        self._req_parent = None
        self._resp_parent = None

        gc.collect()
        for shm in (self._shm_in, self._shm_out):
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception:
                    pass
        self._shm_in = None
        self._shm_out = None
        return self._peak_vram_gb

    def __enter__(self) -> ProcessIsolatedFP8Encoder:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
