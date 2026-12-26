"""Pure-C ABI ctypes loader for libdiffusion_exato_sm86.so and optional libampere_int8_attention.so."""
from __future__ import annotations

import ctypes
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_LIB_PATH = _DIR / "libdiffusion_exato_sm86.so"
_AIA_PATH = _DIR / "libampere_int8_attention.so"

_P = ctypes.c_void_p
_I = ctypes.c_int
_I64 = ctypes.c_int64
_U32 = ctypes.c_uint32
_U64 = ctypes.c_uint64
_F = ctypes.c_float

_lib: ctypes.CDLL | None = None
_aia: ctypes.CDLL | None = None


class AiaProblem(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("batch", ctypes.c_int32),
        ("heads_q", ctypes.c_int32),
        ("heads_kv", ctypes.c_int32),
        ("seq_q", ctypes.c_int32),
        ("seq_kv", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("q_stride", ctypes.c_int64 * 3),
        ("k_stride", ctypes.c_int64 * 3),
        ("v_stride", ctypes.c_int64 * 3),
        ("o_stride", ctypes.c_int64 * 3),
        ("scale", ctypes.c_float),
        ("has_mask", ctypes.c_int32),
    ]


def get_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(str(_LIB_PATH))

    lib.de_api_version.argtypes = []
    lib.de_api_version.restype = _U32

    lib.de_quant_convrot256.argtypes = [_P, _P, _P, _I64, _I64, _I, _I, _I, _U64, _P]
    lib.de_quant_convrot256.restype = _I

    lib.de_quant_convrot256_pair.argtypes = [_P, _P, _P, _P, _I64, _I64, _I, _P]
    lib.de_quant_convrot256_pair.restype = _I

    lib.de_rmsnorm_adaln_quant256.argtypes = [_P, _P, _P, _P, _P, _I64, _I64, _I64, _F, _I, _P]
    lib.de_rmsnorm_adaln_quant256.restype = _I

    lib.de_qk_rmsrope.argtypes = [_P, _P, _P, _P, _I64, _I64, _I64, _I64, _F, _I, _P]
    lib.de_qk_rmsrope.restype = _I

    lib.de_qk_rmsrope_strided.argtypes = [_P, _P, _P, _P, _I64, _I64, _I64, _I64, _I64, _F, _I, _P]
    lib.de_qk_rmsrope_strided.restype = _I

    lib.de_silu_cat.argtypes = [_P, _I64, _P, _I64, _P, _I64, _I64, _I, _I, _P]
    lib.de_silu_cat.restype = _I

    lib.de_pos_gate_res.argtypes = [_P, _P, _P, _P, _P, _I64, _I64, _I, _F, _I, _P]
    lib.de_pos_gate_res.restype = _I

    lib.de_pre_mod_quant.argtypes = [_P, _P, _P, _P, _P, _I64, _I64, _I, _F, _I, _P]
    lib.de_pre_mod_quant.restype = _I

    lib.de_prod_adaln_quant.argtypes = [_P, _P, _P, _P, _I64, _I64, _I64, _I64, _I64, _F, _I, _P]
    lib.de_prod_adaln_quant.restype = _I

    lib.dp_128x256x64_s3_sw8.argtypes = [_P, _P, _P, _P, _P, _I, _I, _I, _P]
    lib.dp_128x256x64_s3_sw8.restype = _I

    lib.dpr_128x256x64_s3_sw16.argtypes = [_P, _P, _P, _P, _P, _P, _P, _I, _I, _I, _P]
    lib.dpr_128x256x64_s3_sw16.restype = _I

    _lib = lib
    return lib


def get_aia() -> ctypes.CDLL | None:
    global _aia
    if _aia is not None:
        return _aia
    if not _AIA_PATH.is_file():
        return None
    lib = ctypes.CDLL(str(_AIA_PATH))
    lib.aia_version.argtypes = []
    lib.aia_version.restype = _U32
    if (lib.aia_version() >> 16) != 1:
        return None
    lib.aia_describe.argtypes = []
    lib.aia_describe.restype = ctypes.c_char_p
    lib.aia_supports.argtypes = [_I, ctypes.POINTER(AiaProblem)]
    lib.aia_supports.restype = _I
    lib.aia_unsupported_reason.argtypes = [_I, ctypes.POINTER(AiaProblem)]
    lib.aia_unsupported_reason.restype = ctypes.c_char_p
    lib.aia_workspace_size.argtypes = [ctypes.POINTER(AiaProblem), ctypes.POINTER(ctypes.c_size_t)]
    lib.aia_workspace_size.restype = _I
    lib.aia_forward.argtypes = [_P, _P, _P, _P, _P, _P, ctypes.c_size_t, _P]
    lib.aia_forward.restype = _I
    lib.aia_last_error.argtypes = []
    lib.aia_last_error.restype = ctypes.c_char_p
    _aia = lib
    return lib
