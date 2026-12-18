"""Bidirectional converter & inspector between native .udit checkpoints and .safetensors."""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np

try:
    from scripts.build_dataset_cache import bf16_u16_to_f32, f32_to_bf16_u16
except ImportError:
    from build_dataset_cache import bf16_u16_to_f32, f32_to_bf16_u16

UDIT_CKPT_MAGIC = 0x0042343054494455
UDIT_CKPT_VERSION = 1
_COPY_CHUNK_BYTES = 4 * 1024 * 1024


def _copy_exact(src: BinaryIO, dst: BinaryIO, nbytes: int) -> None:
    """Copy exactly nbytes from src to dst in bounded memory chunks."""
    remaining = nbytes
    while remaining > 0:
        chunk = src.read(min(_COPY_CHUNK_BYTES, remaining))
        if not chunk:
            raise EOFError(f"Unexpected EOF while copying tensor payload ({remaining} bytes left)")
        dst.write(chunk)
        remaining -= len(chunk)


def _read_exact(src: BinaryIO, nbytes: int) -> bytes:
    """Read exactly nbytes from src or raise EOFError."""
    data = src.read(nbytes)
    if len(data) != nbytes:
        raise EOFError(f"Unexpected EOF: expected {nbytes} bytes, got {len(data)}")
    return data


def read_udit_checkpoint(path: str | Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Read a native binary .udit checkpoint into (config_dict, {name: float32 ndarray})."""
    ckpt_path = Path(path)
    with ckpt_path.open("rb") as f:
        magic, ver, cfg_len, num_tensors = struct.unpack("<QIII", _read_exact(f, 20))
        if magic != UDIT_CKPT_MAGIC or ver != UDIT_CKPT_VERSION:
            raise ValueError(f"Invalid .udit header in {ckpt_path}: magic={hex(magic)} ver={ver}")
        cfg = json.loads(_read_exact(f, cfg_len).decode("utf-8"))
        tensors: dict[str, np.ndarray] = {}
        for _ in range(num_tensors):
            (name_len,) = struct.unpack("<I", _read_exact(f, 4))
            name = _read_exact(f, name_len).decode("utf-8")
            (ndim,) = struct.unpack("<I", _read_exact(f, 4))
            shape = struct.unpack(f"<{ndim}q", _read_exact(f, 8 * ndim))
            numel = math.prod(shape)
            raw = np.frombuffer(_read_exact(f, numel * 2), dtype=np.uint16)
            tensors[name] = bf16_u16_to_f32(raw).reshape(shape)
    return cfg, tensors


def write_udit_checkpoint(
    path: str | Path, config: dict[str, object], tensors: dict[str, np.ndarray]
) -> Path:
    """Write a native binary .udit checkpoint from (config_dict, {name: ndarray})."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_bytes = json.dumps(config, indent=2).encode("utf-8")
    with out_path.open("wb") as f:
        f.write(
            struct.pack("<QIII", UDIT_CKPT_MAGIC, UDIT_CKPT_VERSION, len(cfg_bytes), len(tensors))
        )
        f.write(cfg_bytes)
        for name, arr in tensors.items():
            name_b = name.encode("utf-8")
            shape = tuple(int(d) for d in arr.shape)
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<I", len(shape)))
            f.write(struct.pack(f"<{len(shape)}q", *shape))
            f.write(f32_to_bf16_u16(arr).tobytes())
    return out_path


def udit_to_safetensors(
    udit_path: str | Path, out_safetensors: str | Path, strip_aux: bool = True
) -> dict[str, int]:
    """Stream-convert .udit checkpoint to native BF16 .safetensors (zero FP32 expansion)."""
    src_path = Path(udit_path)
    dst_path = Path(out_safetensors)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    selected: list[tuple[str, list[int], int, int]] = []
    total_params = 0

    with src_path.open("rb") as src_f:
        magic, ver, cfg_len, num_tensors = struct.unpack("<QIII", _read_exact(src_f, 20))
        if magic != UDIT_CKPT_MAGIC or ver != UDIT_CKPT_VERSION:
            raise ValueError(f"Invalid .udit header in {src_path}: magic={hex(magic)} ver={ver}")
        cfg = json.loads(_read_exact(src_f, cfg_len).decode("utf-8"))

        for _ in range(num_tensors):
            (name_len,) = struct.unpack("<I", _read_exact(src_f, 4))
            name = _read_exact(src_f, name_len).decode("utf-8")
            (ndim,) = struct.unpack("<I", _read_exact(src_f, 4))
            shape = [int(d) for d in struct.unpack(f"<{ndim}q", _read_exact(src_f, 8 * ndim))]
            numel = math.prod(shape)
            nbytes = numel * 2
            data_pos = src_f.tell()
            src_f.seek(nbytes, io.SEEK_CUR)

            if not strip_aux or not name.startswith("aux."):
                selected.append((name, shape, data_pos, nbytes))
                total_params += numel

        header: dict[str, object] = {"__metadata__": {"udit_config": json.dumps(cfg)}}
        offset = 0
        for name, shape, _, nbytes in selected:
            header[name] = {
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes

        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad

        with dst_path.open("wb") as dst_f:
            dst_f.write(struct.pack("<Q", len(header_bytes)))
            dst_f.write(header_bytes)
            for _, _, data_pos, nbytes in selected:
                src_f.seek(data_pos)
                _copy_exact(src_f, dst_f, nbytes)

    return {
        "num_tensors": len(selected),
        "total_params": int(total_params),
    }


def safetensors_to_udit(
    safetensors_path: str | Path, out_udit: str | Path, config: dict[str, object]
) -> dict[str, int]:
    """Stream-convert .safetensors (BF16/F32/F16/F64) back into native BF16 .udit checkpoint."""
    src_path = Path(safetensors_path)
    dst_path = Path(out_udit)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    file_size = src_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Invalid .safetensors file (too small): {src_path}")

    with src_path.open("rb") as src_f:
        (header_len,) = struct.unpack("<Q", _read_exact(src_f, 8))
        if header_len > file_size - 8:
            raise ValueError(
                f"Invalid .safetensors header length {header_len} for {src_path} ({file_size} B)"
            )
        header = json.loads(_read_exact(src_f, header_len).decode("utf-8"))
        data_base = 8 + header_len
        entries = [(k, v) for k, v in header.items() if k != "__metadata__"]

        cfg_bytes = json.dumps(config, indent=2).encode("utf-8")
        total_params = 0

        with dst_path.open("wb") as dst_f:
            dst_f.write(
                struct.pack(
                    "<QIII", UDIT_CKPT_MAGIC, UDIT_CKPT_VERSION, len(cfg_bytes), len(entries)
                )
            )
            dst_f.write(cfg_bytes)

            for name, meta in entries:
                dtype = str(meta["dtype"])
                shape = tuple(int(d) for d in meta["shape"])
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                nbytes = end - start
                numel = math.prod(shape)

                name_b = name.encode("utf-8")
                dst_f.write(struct.pack("<I", len(name_b)))
                dst_f.write(name_b)
                dst_f.write(struct.pack("<I", len(shape)))
                dst_f.write(struct.pack(f"<{len(shape)}q", *shape))

                src_f.seek(data_base + start)
                if dtype == "BF16":
                    if nbytes != numel * 2:
                        raise ValueError(
                            f"Tensor {name!r} BF16 byte size mismatch: {nbytes} != {numel * 2}"
                        )
                    _copy_exact(src_f, dst_f, nbytes)
                elif dtype == "F32":
                    if nbytes != numel * 4:
                        raise ValueError(
                            f"Tensor {name!r} F32 byte size mismatch: {nbytes} != {numel * 4}"
                        )
                    arr = np.frombuffer(_read_exact(src_f, nbytes), dtype=np.float32)
                    dst_f.write(f32_to_bf16_u16(arr).tobytes())
                elif dtype == "F16":
                    if nbytes != numel * 2:
                        raise ValueError(
                            f"Tensor {name!r} F16 byte size mismatch: {nbytes} != {numel * 2}"
                        )
                    arr = np.frombuffer(_read_exact(src_f, nbytes), dtype=np.float16).astype(
                        np.float32
                    )
                    dst_f.write(f32_to_bf16_u16(arr).tobytes())
                elif dtype == "F64":
                    if nbytes != numel * 8:
                        raise ValueError(
                            f"Tensor {name!r} F64 byte size mismatch: {nbytes} != {numel * 8}"
                        )
                    arr = np.frombuffer(_read_exact(src_f, nbytes), dtype=np.float64).astype(
                        np.float32
                    )
                    dst_f.write(f32_to_bf16_u16(arr).tobytes())
                else:
                    raise ValueError(f"Unsupported safetensors dtype {dtype!r} for tensor {name!r}")

                total_params += numel

    return {
        "num_tensors": len(entries),
        "total_params": int(total_params),
    }


def main() -> int:
    """CLI entry point for .udit <-> .safetensors conversion."""
    parser = argparse.ArgumentParser(description="Convert between .udit and .safetensors")
    parser.add_argument("src", type=Path, help="Source checkpoint (.udit or .safetensors)")
    parser.add_argument("dst", type=Path, help="Destination checkpoint (.safetensors or .udit)")
    parser.add_argument("--config", type=Path, help="JSON config (required for safetensors->udit)")
    parser.add_argument("--keep-aux", action="store_true", help="Keep auxiliary training heads")
    args = parser.parse_args()

    if args.src.suffix == ".udit":
        stats = udit_to_safetensors(args.src, args.dst, strip_aux=not args.keep_aux)
        print(
            f"Exported {args.dst}: {stats['num_tensors']} tensors, {stats['total_params']} params"
        )
        return 0
    if args.src.suffix == ".safetensors":
        if not args.config:
            parser.error("--config is required when converting .safetensors -> .udit")
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        stats = safetensors_to_udit(args.src, args.dst, cfg)
        print(
            f"Imported {args.dst}: {stats['num_tensors']} tensors, {stats['total_params']} params"
        )
        return 0

    parser.error("Unsupported source extension; expected .udit or .safetensors")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
