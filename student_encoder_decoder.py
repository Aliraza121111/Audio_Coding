from __future__ import annotations

import io
import struct
from typing import Optional, Tuple

import numpy as np

try:
    from scipy.signal import resample_poly  # type: ignore
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

# --- Required by wrapper ---
LOOKAHEAD_MS: float = 0.0

# --- Wrapper contract ---
IN_SR = 16000
FRAME_SIZE = 320  # 20ms @ 16kHz

# --- EnCodec settings ---
MODEL_SR = 24000
TARGET_BW_KBPS = 12.0  # try 6.0 to reduce bitrate, 12.0 for clarity
DEVICE = "cpu"

# EnCodec 24k model internal hop is 320 samples (13.33ms at 24k)
ENCODEC_HOP = 320

_model = None


def _get_model():
    global _model
    if _model is not None:
        return _model

    try:
        from encodec import EncodecModel  # type: ignore
        import torch  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "EnCodec is required. Install:\n"
            "  pip install encodec torch numpy scipy\n"
            f"Import error: {e}"
        )

    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(float(TARGET_BW_KBPS))
    model.to(DEVICE)
    model.eval()
    _model = model
    return _model


def _resample_1d(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    x = x.astype(np.float32, copy=False)

    if _HAVE_SCIPY:
        import math
        g = math.gcd(sr_in, sr_out)
        up = sr_out // g
        down = sr_in // g
        return resample_poly(x, up, down).astype(np.float32, copy=False)

    # fallback: linear interp
    n_out = int(round(len(x) * (sr_out / sr_in)))
    if n_out <= 0:
        return np.zeros((0,), dtype=np.float32)
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False, dtype=np.float32)
    xq = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float32)
    return np.interp(xq, xp, x).astype(np.float32, copy=False)


# ======================
# Payload format
# ======================
# magic(4) "EC24"
# ver(u8)
# orig_len24(u16)   # original 24k length (480 for a 20ms@16k frame)
# has_scale(u8)     # 0/1
# codes blob:
#   ndim(u8), shape(u16*ndim), nbytes(u32), raw(uint16)
# scales blob if has_scale:
#   ndim(u8), shape(u16*ndim), nbytes(u32), raw(float16)
_MAGIC = b"EC24"
_VER = 1


def _pack_u16_array(arr: np.ndarray) -> bytes:
    arr = np.asarray(arr)
    if arr.dtype != np.uint16:
        arr = arr.astype(np.uint16, copy=False)
    if arr.ndim > 255:
        raise ValueError("Too many dims")
    if any(d > 65535 for d in arr.shape):
        raise ValueError("Dim too large")
    header = struct.pack("!B", arr.ndim) + b"".join(struct.pack("!H", int(d)) for d in arr.shape)
    raw = arr.tobytes(order="C")
    header += struct.pack("!I", len(raw))
    return header + raw


def _unpack_u16_array(buf: memoryview, off: int) -> Tuple[np.ndarray, int]:
    (ndim,) = struct.unpack_from("!B", buf, off)
    off += 1
    shape = []
    for _ in range(ndim):
        (d,) = struct.unpack_from("!H", buf, off)
        off += 2
        shape.append(int(d))
    (nbytes,) = struct.unpack_from("!I", buf, off)
    off += 4
    raw = buf[off:off + nbytes]
    off += nbytes
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(tuple(shape))
    return arr, off


def _pack_f16_array(arr: np.ndarray) -> bytes:
    arr = np.asarray(arr)
    if arr.dtype != np.float16:
        arr = arr.astype(np.float16, copy=False)
    if arr.ndim > 255:
        raise ValueError("Too many dims")
    if any(d > 65535 for d in arr.shape):
        raise ValueError("Dim too large")
    header = struct.pack("!B", arr.ndim) + b"".join(struct.pack("!H", int(d)) for d in arr.shape)
    raw = arr.tobytes(order="C")
    header += struct.pack("!I", len(raw))
    return header + raw


def _unpack_f16_array(buf: memoryview, off: int) -> Tuple[np.ndarray, int]:
    (ndim,) = struct.unpack_from("!B", buf, off)
    off += 1
    shape = []
    for _ in range(ndim):
        (d,) = struct.unpack_from("!H", buf, off)
        off += 2
        shape.append(int(d))
    (nbytes,) = struct.unpack_from("!I", buf, off)
    off += 4
    raw = buf[off:off + nbytes]
    off += nbytes
    arr = np.frombuffer(raw, dtype=np.float16).reshape(tuple(shape))
    return arr, off


def _pack_payload(orig_len24: int, codes_u16: np.ndarray, scales_f16: Optional[np.ndarray]) -> bytes:
    out = io.BytesIO()
    out.write(_MAGIC)
    out.write(struct.pack("!B", _VER))
    out.write(struct.pack("!H", int(orig_len24)))
    out.write(struct.pack("!B", 1 if scales_f16 is not None else 0))
    out.write(_pack_u16_array(codes_u16))
    if scales_f16 is not None:
        out.write(_pack_f16_array(scales_f16))
    return out.getvalue()


def _unpack_payload(payload: bytes) -> Tuple[int, np.ndarray, Optional[np.ndarray]]:
    buf = memoryview(payload)
    if len(buf) < 8:
        raise ValueError("payload too small")
    if bytes(buf[:4]) != _MAGIC:
        raise ValueError("bad magic")
    (ver,) = struct.unpack_from("!B", buf, 4)
    if ver != _VER:
        raise ValueError(f"bad version {ver}")
    (orig_len24,) = struct.unpack_from("!H", buf, 5)
    (has_scale,) = struct.unpack_from("!B", buf, 7)
    off = 8
    codes_u16, off = _unpack_u16_array(buf, off)
    scales_f16 = None
    if has_scale:
        scales_f16, off = _unpack_f16_array(buf, off)
    return int(orig_len24), codes_u16, scales_f16


def _extract_codes_and_scale(encoded):
    """Handle encodec returning tuple/list or an object with .codes/.scale."""
    if not encoded:
        raise RuntimeError("EnCodec encode returned empty list.")
    frame = encoded[0]
    if hasattr(frame, "codes"):
        codes = frame.codes
        scale = getattr(frame, "scale", None)
        return codes, scale
    if isinstance(frame, (tuple, list)):
        if len(frame) == 2:
            return frame[0], frame[1]
        if len(frame) == 1:
            return frame[0], None
    raise RuntimeError("Unknown encodec frame format.")


def _next_multiple(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def my_encoder_logic(audio_frame: np.ndarray) -> bytes:
    # Ensure int16 mono length 320
    if not isinstance(audio_frame, np.ndarray):
        audio_frame = np.array(audio_frame, dtype=np.int16)
    audio_frame = audio_frame.astype(np.int16, copy=False).reshape(-1)
    if audio_frame.size != FRAME_SIZE:
        if audio_frame.size < FRAME_SIZE:
            audio_frame = np.pad(audio_frame, (0, FRAME_SIZE - audio_frame.size), mode="constant")
        else:
            audio_frame = audio_frame[:FRAME_SIZE]

    # int16 -> float32 [-1,1)
    x16 = audio_frame.astype(np.float32) / 32768.0

    # 16k -> 24k
    x24 = _resample_1d(x16, IN_SR, MODEL_SR)

    # expected 20ms at 24k -> 480
    orig_len24 = int(round(MODEL_SR * (FRAME_SIZE / IN_SR)))  # 480
    if x24.size < orig_len24:
        x24 = np.pad(x24, (0, orig_len24 - x24.size), mode="constant")
    elif x24.size > orig_len24:
        x24 = x24[:orig_len24]

    # CRITICAL: pad to hop alignment (multiple of 320)
    padded_len24 = _next_multiple(orig_len24, ENCODEC_HOP)  # 640
    if x24.size < padded_len24:
        x24 = np.pad(x24, (0, padded_len24 - x24.size), mode="constant")

    model = _get_model()
    import torch  # type: ignore

    xt = torch.from_numpy(x24).to(torch.float32).view(1, 1, -1).to(DEVICE)
    with torch.no_grad():
        encoded = model.encode(xt)

    codes_t, scale_t = _extract_codes_and_scale(encoded)

    codes_u16 = codes_t.detach().to("cpu").numpy().astype(np.uint16, copy=False)

    scales_f16 = None
    if scale_t is not None:
        scales_f16 = scale_t.detach().to("cpu").numpy().astype(np.float16, copy=False)

    return _pack_payload(orig_len24=orig_len24, codes_u16=codes_u16, scales_f16=scales_f16)


def my_decoder_logic(codec_data: bytes) -> np.ndarray:
    if not isinstance(codec_data, (bytes, bytearray, memoryview)):
        raise TypeError("codec_data must be bytes-like")

    orig_len24, codes_u16, scales_f16 = _unpack_payload(bytes(codec_data))

    model = _get_model()
    import torch  # type: ignore

    codes = torch.from_numpy(codes_u16.astype(np.int64, copy=False)).to(DEVICE)

    scale = None
    if scales_f16 is not None:
        scale = torch.from_numpy(scales_f16.astype(np.float32, copy=False)).to(DEVICE)

    frames = [(codes, scale)]
    with torch.no_grad():
        y24 = model.decode(frames)  # (1,1,T)

    y24_np = y24.detach().to("cpu").numpy().reshape(-1).astype(np.float32, copy=False)

    # Trim back to original 480 samples BEFORE resampling
    if y24_np.size < orig_len24:
        y24_np = np.pad(y24_np, (0, orig_len24 - y24_np.size), mode="constant")
    else:
        y24_np = y24_np[:orig_len24]

    # 24k -> 16k => should become ~320 samples
    y16 = _resample_1d(y24_np, MODEL_SR, IN_SR)

    # Force exactly 320 samples
    if y16.size < FRAME_SIZE:
        y16 = np.pad(y16, (0, FRAME_SIZE - y16.size), mode="constant")
    elif y16.size > FRAME_SIZE:
        y16 = y16[:FRAME_SIZE]

    y16 = np.clip(y16, -1.0, 1.0)
    out_i16 = (y16 * 32767.0).astype(np.int16, copy=False)

    # IMPORTANT: return numpy array (wrapper will .tobytes())
    return out_i16
