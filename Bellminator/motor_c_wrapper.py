"""Interface Python (ctypes) para o motor nativo em C `motor_nativo.so`.

Carrega a biblioteca compartilhada compilada com zero dependências externas.
Em arquiteturas não compatíveis, sinaliza `MOTOR_NATIVO_OK = False` para que o
agente utilize automaticamente o motor de fallback em Python puro.
"""

import ctypes
import os
import sys
from typing import Any
import numpy as np

try:
    from .rede_ntuple import TABELAS_B2T_C
except ImportError:
    _dir_local = os.path.dirname(os.path.abspath(__file__))
    if _dir_local not in sys.path:
        sys.path.insert(0, _dir_local)
    from rede_ntuple import TABELAS_B2T_C  # type: ignore[import-not-found]

_DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
_CAMINHO_SO = os.path.join(_DIR_ATUAL, "motor_nativo.so")

# Mantém referência global às tabelas B2T em int32 para garantir ponteiro fixo em C
_TABELAS_CONTIGUAS: np.ndarray = np.ascontiguousarray(TABELAS_B2T_C, dtype=np.int32)
_PTR_TABELAS = _TABELAS_CONTIGUAS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

# Tamanhos de tabela de transposição (potências de 2)
TT_BUSCA_ENTRADAS = 1 << 19       #   524.288 entradas * 24 bytes = 12 MB
TT_BUSCA_MASK = TT_BUSCA_ENTRADAS - 1
TT_FIM_ENTRADAS = 1 << 19         #   524.288 entradas * 24 bytes = 12 MB
TT_FIM_MASK = TT_FIM_ENTRADAS - 1

TIPO_CALLBACK_TEMPO = ctypes.CFUNCTYPE(ctypes.c_int32)
_CALLBACK_NULO = TIPO_CALLBACK_TEMPO(0)

_LIB = None
MOTOR_NATIVO_OK = False

try:
    if os.path.exists(_CAMINHO_SO):
        _lib = ctypes.CDLL(_CAMINHO_SO)

        _lib.movimentos_legais_c.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        _lib.movimentos_legais_c.restype = ctypes.c_uint64

        _lib.avaliar_ntuple_c.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        _lib.avaliar_ntuple_c.restype = ctypes.c_float

        _lib.buscar_melhor_jogada_c.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            TIPO_CALLBACK_TEMPO,
        ]
        _lib.buscar_melhor_jogada_c.restype = ctypes.c_int32

        _lib.resolver_fim_exato_c.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            TIPO_CALLBACK_TEMPO,
        ]
        _lib.resolver_fim_exato_c.restype = ctypes.c_int32

        # Teste rápido de sanidade da biblioteca carregada
        if _lib.movimentos_legais_c(ctypes.c_uint64((1 << 28) | (1 << 35)), ctypes.c_uint64((1 << 27) | (1 << 36))) != 0:
            _LIB = _lib
            MOTOR_NATIVO_OK = True
except Exception:
    _LIB = None
    MOTOR_NATIVO_OK = False


def alocar_tt_busca(num_entradas: int = TT_BUSCA_ENTRADAS) -> np.ndarray:
    """Aloca buffer contíguo para a tabela de transposição de meio de jogo (24 B/entrada)."""
    return np.zeros(num_entradas * 24, dtype=np.uint8)


def alocar_tt_fim(num_entradas: int = TT_FIM_ENTRADAS) -> np.ndarray:
    """Aloca buffer contíguo para a tabela de transposição do solucionador exato (24 B/entrada)."""
    return np.zeros(num_entradas * 24, dtype=np.uint8)


def avaliar_ntuple_nativo(meu: int, opo: int, pesos_planos: np.ndarray) -> float:
    """Avalia uma posição usando o motor nativo em C."""
    assert _LIB is not None
    ptr_pesos = pesos_planos.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return float(_LIB.avaliar_ntuple_c(meu, opo, ptr_pesos, _PTR_TABELAS))


def buscar_melhor_jogada_nativo(
    meu: int,
    opo: int,
    prof_max: int,
    orcamento_nos: int,
    pesos_planos: np.ndarray,
    tt_buf: np.ndarray,
    tt_mask: int,
    idade_tt: int,
    cb_tempo: Any = None,
) -> tuple[int, float, int, int]:
    """Executa busca PVS com aprofundamento iterativo em C.

    Retorna (indice_casa_0_63, valor, nos_executados, profundidade_alcancada).
    """
    assert _LIB is not None
    ptr_pesos = pesos_planos.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    val_out = ctypes.c_float(0.0)
    nos_out = ctypes.c_int64(0)
    prof_out = ctypes.c_int32(0)
    cb = _CALLBACK_NULO if cb_tempo is None else cb_tempo

    casa = int(
        _LIB.buscar_melhor_jogada_c(
            meu,
            opo,
            prof_max,
            orcamento_nos,
            ptr_pesos,
            _PTR_TABELAS,
            tt_buf.ctypes.data,
            tt_mask,
            idade_tt & 0xFF,
            ctypes.byref(val_out),
            ctypes.byref(nos_out),
            ctypes.byref(prof_out),
            cb,
        )
    )
    return casa, float(val_out.value), int(nos_out.value), int(prof_out.value)


def resolver_fim_nativo(
    meu: int,
    opo: int,
    alpha: int,
    beta: int,
    orcamento_nos: int,
    tt_fim_buf: np.ndarray,
    tt_fim_mask: int,
    cb_tempo: Any = None,
) -> tuple[int, int, int, bool]:
    """Executa o solucionador exato de fim de jogo em C.

    Retorna (indice_casa_0_63, placar_diff, nos_executados, abortado).
    """
    assert _LIB is not None
    placar_out = ctypes.c_int32(0)
    nos_out = ctypes.c_int64(0)
    abort_out = ctypes.c_int32(0)
    cb = _CALLBACK_NULO if cb_tempo is None else cb_tempo

    casa = int(
        _LIB.resolver_fim_exato_c(
            meu,
            opo,
            alpha,
            beta,
            orcamento_nos,
            tt_fim_buf.ctypes.data,
            tt_fim_mask,
            ctypes.byref(placar_out),
            ctypes.byref(nos_out),
            ctypes.byref(abort_out),
            cb,
        )
    )
    return casa, int(placar_out.value), int(nos_out.value), bool(abort_out.value)
