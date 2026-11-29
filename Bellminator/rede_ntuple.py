"""Rede N-Tuple Simétrica de 10 estágios com Aprendizado por Diferença Temporal TD(lambda).

Arquitetura v2:
- 10 estágios por contagem de peças (4..9, 10..15, ..., 58..64)
- 8 famílias de padrões (34 instâncias por posição):
  * 4x borda_2x (8 da borda + 2 casas X = 10 células)
  * 8x canto_2x5 (bloco 2x5 nos cantos = 10 células, órbita diédrica completa)
  * 4x canto_3x3 (bloco 3x3 nos cantos = 9 células)
  * 4x linha_2, 4x linha_3, 4x linha_4 (linhas e colunas internas = 8 células)
  * 2x diag_8 (diagonais principais = 8 células)
  * 4x diag_7 (diagonais secundárias = 7 células)
- 4 características globais aprendidas (mobilidade, estabilidade, fronteira, paridade) + viés
- Armazenamento contíguo em float32 para leitura direta em zero-copy pelo motor C nativo.
"""

import math
import os
import sys
import numpy as np

try:
    from .motor_bitboard import (
        MASCARA_64,
        contar_estaveis_bordas,
        contar_fronteira,
        movimentos_legais,
    )
except ImportError:
    _dir_local = os.path.dirname(os.path.abspath(__file__))
    if _dir_local not in sys.path:
        sys.path.insert(0, _dir_local)
    from motor_bitboard import (  # type: ignore[import-not-found]
        MASCARA_64,
        contar_estaveis_bordas,
        contar_fronteira,
        movimentos_legais,
    )

# Constantes de extração rápida de diagonais
_MULT_DIAG = 0x0101010101010101
_DIAG_PRINC = 0x8040201008040201
_DIAG_ANTI = 0x0102040810204080
_DIAG7_UR = 0x0080402010080402
_DIAG7_LL = 0x4020100804020100
_DIAG7_UL = 0x0001020408102040
_DIAG7_LR = 0x0204081020408000

# Tabelas de conversão rápida: bits -> inteiro em base 3
_B2T8: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(8)) for b in range(256))
_B2T7: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(7)) for b in range(128))
_B2T5: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(5)) for b in range(32))
_B2T5_REV: tuple[int, ...] = tuple(sum(((b >> (4 - k)) & 1) * (3**k) for k in range(5)) for b in range(32))
_B2T3: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(3)) for b in range(8))
_B2T3_REV: tuple[int, ...] = tuple(sum(((b >> (2 - k)) & 1) * (3**k) for k in range(3)) for b in range(8))

# Tabela contígua única em int32 para passagem direta ao motor C (464 inteiros)
TABELAS_B2T_C: np.ndarray = np.array(
    list(_B2T8) + list(_B2T7) + list(_B2T5) + list(_B2T5_REV) + list(_B2T3) + list(_B2T3_REV),
    dtype=np.int32,
)

# 10 estágios da partida (6 peças por estágio)
NUM_ESTAGIOS = 10

# Tamanhos de cada tabela em base 3
TAM_BORDA_2X = 3**10   # 59.049
TAM_CANTO_2X5 = 3**10  # 59.049
TAM_CANTO_3X3 = 3**9   # 19.683
TAM_LINHA_8 = 3**8     #  6.561
TAM_DIAG_7 = 3**7      #  2.187
TAM_GLOBAIS = 5        # [mobilidade, estabilidade, fronteira, paridade, vies]

# Offsets exatos dentro de cada estágio (espelhados exatamente em motor_nativo.c)
OFF_BORDA_2X = 0
OFF_CANTO_2X5 = OFF_BORDA_2X + TAM_BORDA_2X       # 59.049
OFF_CANTO_3X3 = OFF_CANTO_2X5 + TAM_CANTO_2X5     # 118.098
OFF_LINHA_2 = OFF_CANTO_3X3 + TAM_CANTO_3X3       # 137.781
OFF_LINHA_3 = OFF_LINHA_2 + TAM_LINHA_8           # 144.342
OFF_LINHA_4 = OFF_LINHA_3 + TAM_LINHA_8           # 150.903
OFF_DIAG_8 = OFF_LINHA_4 + TAM_LINHA_8            # 157.464
OFF_DIAG_7 = OFF_DIAG_8 + TAM_LINHA_8             # 164.025
OFF_GLOBAIS = OFF_DIAG_7 + TAM_DIAG_7             # 166.212
TOTAL_PESOS_ESTAGIO = OFF_GLOBAIS + TAM_GLOBAIS   # 166.217


def _transpor_bb(x: int) -> int:
    """Transpõe um bitboard 8x8 em 3 operações paralelas (linhas <-> colunas)."""
    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AA
    x = x ^ t ^ (t << 7)
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCC
    x = x ^ t ^ (t << 14)
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0
    return x ^ t ^ (t << 28)


def _gerar_espelho_base3(comprimento: int) -> tuple[int, ...]:
    """Gera tabela de índice espelhado para padrões lineares em base 3."""
    tam = 3**comprimento
    espelho = [0] * tam
    for idx in range(tam):
        x = idx
        rev = 0
        for _ in range(comprimento):
            rev = rev * 3 + (x % 3)
            x //= 3
        espelho[idx] = rev
    return tuple(espelho)


def _gerar_espelho_borda2x() -> tuple[int, ...]:
    """Gera espelho horizontal para o padrão borda_2x (8 células da borda + 2 casas X)."""
    esp8 = _gerar_espelho_base3(8)
    espelho = [0] * TAM_BORDA_2X
    for x2 in range(3):
        for x1 in range(3):
            base_in = (x1 + 3 * x2) * 6561
            base_out = (x2 + 3 * x1) * 6561
            for b in range(6561):
                espelho[base_in + b] = base_out + esp8[b]
    return tuple(espelho)


def _gerar_transposta_canto3x3() -> tuple[int, ...]:
    """Gera índice transposto (reflexão diagonal) para o bloco canto 3x3."""
    espelho = [0] * TAM_CANTO_3X3
    for idx in range(TAM_CANTO_3X3):
        x = idx
        cel = [0] * 9
        for i in range(9):
            cel[i] = x % 3
            x //= 3
        t_idx = 0
        pot = 1
        for r in range(3):
            for c in range(3):
                t_idx += cel[c * 3 + r] * pot
                pot *= 3
        espelho[idx] = t_idx
    return tuple(espelho)


_CACHE_SIMETRIAS: dict[str, tuple[int, ...]] = {}


def _obter_simetrias() -> dict[str, tuple[int, ...]]:
    """Inicializa preguiçosamente as tabelas de simetria usadas na atualização TD."""
    if not _CACHE_SIMETRIAS:
        _CACHE_SIMETRIAS["borda_2x"] = _gerar_espelho_borda2x()
        _CACHE_SIMETRIAS["canto_3x3"] = _gerar_transposta_canto3x3()
        _CACHE_SIMETRIAS["linha_8"] = _gerar_espelho_base3(8)
        _CACHE_SIMETRIAS["diag_7"] = _gerar_espelho_base3(7)
    return _CACHE_SIMETRIAS


class RedeNTuple:
    """Rede N-Tuple Simétrica de 10 estágios com armazenamento contíguo em float32."""

    def __init__(self) -> None:
        self.pesos_planos: np.ndarray = np.zeros(
            (NUM_ESTAGIOS, TOTAL_PESOS_ESTAGIO), dtype=np.float32
        )
        self._atualizar_vistas()
        self.pesos_globais[:, :4] = np.array([0.35, 0.20, 0.10, 0.05], dtype=np.float32)

    def _atualizar_vistas(self) -> None:
        """Cria visões (sem cópia) para cada família de padrão em `self.pesos_planos`."""
        p = self.pesos_planos
        self.borda_2x = p[:, OFF_BORDA_2X:OFF_CANTO_2X5]
        self.canto_2x5 = p[:, OFF_CANTO_2X5:OFF_CANTO_3X3]
        self.canto_3x3 = p[:, OFF_CANTO_3X3:OFF_LINHA_2]
        self.linha_2 = p[:, OFF_LINHA_2:OFF_LINHA_3]
        self.linha_3 = p[:, OFF_LINHA_3:OFF_LINHA_4]
        self.linha_4 = p[:, OFF_LINHA_4:OFF_DIAG_8]
        self.diag_8 = p[:, OFF_DIAG_8:OFF_DIAG_7]
        self.diag_7 = p[:, OFF_DIAG_7:OFF_GLOBAIS]
        self.pesos_globais = p[:, OFF_GLOBAIS:TOTAL_PESOS_ESTAGIO]

    @staticmethod
    def estagio(meu: int, opo: int) -> int:
        """Retorna o estágio (0..9) de acordo com o número total de peças."""
        total = (meu | opo).bit_count()
        idx = (total - 4) // 6
        if idx < 0:
            return 0
        if idx >= NUM_ESTAGIOS:
            return NUM_ESTAGIOS - 1
        return idx

    @staticmethod
    def extrair_indices(meu: int, opo: int) -> tuple[
        tuple[int, int, int, int],
        tuple[int, int, int, int, int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int],
        tuple[int, int, int, int],
    ]:
        """Extrai todos os 34 índices de padrões N-Tuple diretamente dos bitboards."""
        b2t8 = _B2T8
        b2t7 = _B2T7
        b2t5 = _B2T5
        b2t5r = _B2T5_REV
        b2t3 = _B2T3
        b2t3r = _B2T3_REV

        mt = _transpor_bb(meu)
        ot = _transpor_bb(opo)

        # 4 bordas + 2 casas X (10 células cada)
        b0 = (
            b2t8[meu & 0xFF] + 2 * b2t8[opo & 0xFF]
            + 6561 * (((meu >> 9) & 1) + 2 * ((opo >> 9) & 1))
            + 19683 * (((meu >> 14) & 1) + 2 * ((opo >> 14) & 1))
        )
        b1 = (
            b2t8[(meu >> 56) & 0xFF] + 2 * b2t8[(opo >> 56) & 0xFF]
            + 6561 * (((meu >> 49) & 1) + 2 * ((opo >> 49) & 1))
            + 19683 * (((meu >> 54) & 1) + 2 * ((opo >> 54) & 1))
        )
        b2 = (
            b2t8[mt & 0xFF] + 2 * b2t8[ot & 0xFF]
            + 6561 * (((mt >> 9) & 1) + 2 * ((ot >> 9) & 1))
            + 19683 * (((mt >> 14) & 1) + 2 * ((ot >> 14) & 1))
        )
        b3 = (
            b2t8[(mt >> 56) & 0xFF] + 2 * b2t8[(ot >> 56) & 0xFF]
            + 6561 * (((mt >> 49) & 1) + 2 * ((ot >> 49) & 1))
            + 19683 * (((mt >> 54) & 1) + 2 * ((ot >> 54) & 1))
        )

        # 8 cantos 2x5 (órbita diédrica completa: 4 cantos horizontais + 4 transpostos)
        k2_0 = (b2t5[meu & 31] + 2 * b2t5[opo & 31]) + 243 * (b2t5[(meu >> 8) & 31] + 2 * b2t5[(opo >> 8) & 31])
        k2_1 = (b2t5r[(meu >> 3) & 31] + 2 * b2t5r[(opo >> 3) & 31]) + 243 * (b2t5r[(meu >> 11) & 31] + 2 * b2t5r[(opo >> 11) & 31])
        k2_2 = (b2t5[(meu >> 56) & 31] + 2 * b2t5[(opo >> 56) & 31]) + 243 * (b2t5[(meu >> 48) & 31] + 2 * b2t5[(opo >> 48) & 31])
        k2_3 = (b2t5r[(meu >> 59) & 31] + 2 * b2t5r[(opo >> 59) & 31]) + 243 * (b2t5r[(meu >> 51) & 31] + 2 * b2t5r[(opo >> 51) & 31])

        k2_4 = (b2t5[mt & 31] + 2 * b2t5[ot & 31]) + 243 * (b2t5[(mt >> 8) & 31] + 2 * b2t5[(ot >> 8) & 31])
        k2_5 = (b2t5r[(mt >> 3) & 31] + 2 * b2t5r[(ot >> 3) & 31]) + 243 * (b2t5r[(mt >> 11) & 31] + 2 * b2t5r[(ot >> 11) & 31])
        k2_6 = (b2t5[(mt >> 56) & 31] + 2 * b2t5[(ot >> 56) & 31]) + 243 * (b2t5[(mt >> 48) & 31] + 2 * b2t5[(ot >> 48) & 31])
        k2_7 = (b2t5r[(mt >> 59) & 31] + 2 * b2t5r[(ot >> 59) & 31]) + 243 * (b2t5r[(mt >> 51) & 31] + 2 * b2t5r[(ot >> 51) & 31])

        # 4 cantos 3x3 em orientação canônica
        c0 = (
            (b2t3[meu & 7] + 2 * b2t3[opo & 7])
            + 27 * (b2t3[(meu >> 8) & 7] + 2 * b2t3[(opo >> 8) & 7])
            + 729 * (b2t3[(meu >> 16) & 7] + 2 * b2t3[(opo >> 16) & 7])
        )
        c1 = (
            (b2t3r[(meu >> 5) & 7] + 2 * b2t3r[(opo >> 5) & 7])
            + 27 * (b2t3r[(meu >> 13) & 7] + 2 * b2t3r[(opo >> 13) & 7])
            + 729 * (b2t3r[(meu >> 21) & 7] + 2 * b2t3r[(opo >> 21) & 7])
        )
        c2 = (
            (b2t3[(meu >> 56) & 7] + 2 * b2t3[(opo >> 56) & 7])
            + 27 * (b2t3[(meu >> 48) & 7] + 2 * b2t3[(opo >> 48) & 7])
            + 729 * (b2t3[(meu >> 40) & 7] + 2 * b2t3[(opo >> 40) & 7])
        )
        c3 = (
            (b2t3r[(meu >> 61) & 7] + 2 * b2t3r[(opo >> 61) & 7])
            + 27 * (b2t3r[(meu >> 53) & 7] + 2 * b2t3r[(opo >> 53) & 7])
            + 729 * (b2t3r[(meu >> 45) & 7] + 2 * b2t3r[(opo >> 45) & 7])
        )

        # Linhas e colunas 2, 3, 4
        l2 = (
            b2t8[(meu >> 8) & 0xFF] + 2 * b2t8[(opo >> 8) & 0xFF],
            b2t8[(meu >> 48) & 0xFF] + 2 * b2t8[(opo >> 48) & 0xFF],
            b2t8[(mt >> 8) & 0xFF] + 2 * b2t8[(ot >> 8) & 0xFF],
            b2t8[(mt >> 48) & 0xFF] + 2 * b2t8[(ot >> 48) & 0xFF],
        )
        l3 = (
            b2t8[(meu >> 16) & 0xFF] + 2 * b2t8[(opo >> 16) & 0xFF],
            b2t8[(meu >> 40) & 0xFF] + 2 * b2t8[(opo >> 40) & 0xFF],
            b2t8[(mt >> 16) & 0xFF] + 2 * b2t8[(ot >> 16) & 0xFF],
            b2t8[(mt >> 40) & 0xFF] + 2 * b2t8[(ot >> 40) & 0xFF],
        )
        l4 = (
            b2t8[(meu >> 24) & 0xFF] + 2 * b2t8[(opo >> 24) & 0xFF],
            b2t8[(meu >> 32) & 0xFF] + 2 * b2t8[(opo >> 32) & 0xFF],
            b2t8[(mt >> 24) & 0xFF] + 2 * b2t8[(ot >> 24) & 0xFF],
            b2t8[(mt >> 32) & 0xFF] + 2 * b2t8[(ot >> 32) & 0xFF],
        )

        # 2 diagonais principais (8 células)
        d8_0 = (
            b2t8[(((meu & _DIAG_PRINC) * _MULT_DIAG) & MASCARA_64) >> 56]
            + 2 * b2t8[(((opo & _DIAG_PRINC) * _MULT_DIAG) & MASCARA_64) >> 56]
        )
        d8_1 = (
            b2t8[(((meu & _DIAG_ANTI) * _MULT_DIAG) & MASCARA_64) >> 56]
            + 2 * b2t8[(((opo & _DIAG_ANTI) * _MULT_DIAG) & MASCARA_64) >> 56]
        )

        # 4 diagonais de comprimento 7
        d7 = (
            b2t7[(((meu & _DIAG7_UR) * _MULT_DIAG) & MASCARA_64) >> 57]
            + 2 * b2t7[(((opo & _DIAG7_UR) * _MULT_DIAG) & MASCARA_64) >> 57],
            b2t7[(((meu & _DIAG7_LL) * _MULT_DIAG) & MASCARA_64) >> 56]
            + 2 * b2t7[(((opo & _DIAG7_LL) * _MULT_DIAG) & MASCARA_64) >> 56],
            b2t7[(((meu & _DIAG7_UL) * _MULT_DIAG) & MASCARA_64) >> 56]
            + 2 * b2t7[(((opo & _DIAG7_UL) * _MULT_DIAG) & MASCARA_64) >> 56],
            b2t7[(((meu & _DIAG7_LR) * _MULT_DIAG) & MASCARA_64) >> 57]
            + 2 * b2t7[(((opo & _DIAG7_LR) * _MULT_DIAG) & MASCARA_64) >> 57],
        )

        return (b0, b1, b2, b3), (k2_0, k2_1, k2_2, k2_3, k2_4, k2_5, k2_6, k2_7), (c0, c1, c2, c3), l2, l3, l4, (d8_0, d8_1), d7

    @staticmethod
    def extrair_features_globais(meu: int, opo: int) -> tuple[float, float, float, float]:
        """Extrai 4 características globais normalizadas: mobilidade, estabilidade, fronteira e paridade."""
        mob_m = movimentos_legais(meu, opo).bit_count()
        mob_o = movimentos_legais(opo, meu).bit_count()
        mob = (mob_m - mob_o) / (mob_m + mob_o + 2.0)

        est_m = contar_estaveis_bordas(meu)
        est_o = contar_estaveis_bordas(opo)
        est = (est_m - est_o) / 16.0

        vazios_bb = ~(meu | opo) & MASCARA_64
        fr_m = contar_fronteira(meu, vazios_bb)
        fr_o = contar_fronteira(opo, vazios_bb)
        front = (fr_o - fr_m) / (fr_m + fr_o + 2.0)

        paridade = 1.0 if (vazios_bb.bit_count() & 1) else -1.0
        return mob, est, front, paridade

    def avaliar_bruto(self, meu: int, opo: int) -> float:
        """Retorna a soma linear bruta (sem tanh) da Rede N-Tuple (fallback Python)."""
        est = self.estagio(meu, opo)
        b_idx, k2_idx, c_idx, l2_idx, l3_idx, l4_idx, d8_idx, d7_idx = self.extrair_indices(meu, opo)

        row = self.pesos_planos[est]
        soma = float(
            row[OFF_BORDA_2X + b_idx[0]] + row[OFF_BORDA_2X + b_idx[1]]
            + row[OFF_BORDA_2X + b_idx[2]] + row[OFF_BORDA_2X + b_idx[3]]
            + row[OFF_CANTO_2X5 + k2_idx[0]] + row[OFF_CANTO_2X5 + k2_idx[1]]
            + row[OFF_CANTO_2X5 + k2_idx[2]] + row[OFF_CANTO_2X5 + k2_idx[3]]
            + row[OFF_CANTO_2X5 + k2_idx[4]] + row[OFF_CANTO_2X5 + k2_idx[5]]
            + row[OFF_CANTO_2X5 + k2_idx[6]] + row[OFF_CANTO_2X5 + k2_idx[7]]
            + row[OFF_CANTO_3X3 + c_idx[0]] + row[OFF_CANTO_3X3 + c_idx[1]]
            + row[OFF_CANTO_3X3 + c_idx[2]] + row[OFF_CANTO_3X3 + c_idx[3]]
            + row[OFF_LINHA_2 + l2_idx[0]] + row[OFF_LINHA_2 + l2_idx[1]]
            + row[OFF_LINHA_2 + l2_idx[2]] + row[OFF_LINHA_2 + l2_idx[3]]
            + row[OFF_LINHA_3 + l3_idx[0]] + row[OFF_LINHA_3 + l3_idx[1]]
            + row[OFF_LINHA_3 + l3_idx[2]] + row[OFF_LINHA_3 + l3_idx[3]]
            + row[OFF_LINHA_4 + l4_idx[0]] + row[OFF_LINHA_4 + l4_idx[1]]
            + row[OFF_LINHA_4 + l4_idx[2]] + row[OFF_LINHA_4 + l4_idx[3]]
            + row[OFF_DIAG_8 + d8_idx[0]] + row[OFF_DIAG_8 + d8_idx[1]]
            + row[OFF_DIAG_7 + d7_idx[0]] + row[OFF_DIAG_7 + d7_idx[1]]
            + row[OFF_DIAG_7 + d7_idx[2]] + row[OFF_DIAG_7 + d7_idx[3]]
        )

        mob, stab, front, par = self.extrair_features_globais(meu, opo)
        soma += float(
            row[OFF_GLOBAIS] * mob
            + row[OFF_GLOBAIS + 1] * stab
            + row[OFF_GLOBAIS + 2] * front
            + row[OFF_GLOBAIS + 3] * par
            + row[OFF_GLOBAIS + 4]
        )
        return soma

    def avaliar(self, meu: int, opo: int) -> float:
        """Retorna o valor da posição em [-1.0, +1.0] sob a perspectiva de `meu`."""
        bruto = self.avaliar_bruto(meu, opo)
        if bruto > 20.0:
            return 1.0
        if bruto < -20.0:
            return -1.0
        return math.tanh(bruto)

    def aplicar_gradiente_simetrico(
        self,
        meu: int,
        opo: int,
        grad_escalar: float,
        taxa_aprendizado: float,
        adagrad_acc: np.ndarray | None = None,
    ) -> None:
        """Aplica um passo de gradiente (com simetria 8-fold e AdaGrad opcional) em um estado."""
        est = self.estagio(meu, opo)
        b_idx, k2_idx, c_idx, l2_idx, l3_idx, l4_idx, d8_idx, d7_idx = self.extrair_indices(meu, opo)
        mob, stab, front, par = self.extrair_features_globais(meu, opo)

        row = self.pesos_planos[est]
        acc_row = adagrad_acc[est] if adagrad_acc is not None else None
        sim = _obter_simetrias()
        sim_b = sim["borda_2x"]
        sim_c = sim["canto_3x3"]
        sim_8 = sim["linha_8"]
        sim_7 = sim["diag_7"]

        g_padrao = grad_escalar / 36.0

        def _atualizar_par(offset: int, idx: int, espelho: tuple[int, ...] | None) -> None:
            pos = offset + idx
            if acc_row is not None:
                acc_val = float(acc_row[pos]) + g_padrao * g_padrao
                acc_row[pos] = acc_val
                passo = taxa_aprendizado * g_padrao / math.sqrt(acc_val + 1e-6)
            else:
                passo = taxa_aprendizado * g_padrao
            row[pos] += passo
            if espelho is not None:
                s_idx = espelho[idx]
                if s_idx != idx:
                    pos_s = offset + s_idx
                    if acc_row is not None:
                        acc_row[pos_s] = float(acc_row[pos_s]) + g_padrao * g_padrao
                    row[pos_s] += passo

        for idx in b_idx:
            _atualizar_par(OFF_BORDA_2X, idx, sim_b)
        for idx in k2_idx:
            # As 8 instâncias de canto_2x5 já formam a órbita diédrica completa
            _atualizar_par(OFF_CANTO_2X5, idx, None)
        for idx in c_idx:
            _atualizar_par(OFF_CANTO_3X3, idx, sim_c)
        for idx in l2_idx:
            _atualizar_par(OFF_LINHA_2, idx, sim_8)
        for idx in l3_idx:
            _atualizar_par(OFF_LINHA_3, idx, sim_8)
        for idx in l4_idx:
            _atualizar_par(OFF_LINHA_4, idx, sim_8)
        for idx in d8_idx:
            _atualizar_par(OFF_DIAG_8, idx, sim_8)
        for idx in d7_idx:
            _atualizar_par(OFF_DIAG_7, idx, sim_7)

        # Atualiza pesos lineares globais
        feats = (mob, stab, front, par, 0.2)
        for k, feat in enumerate(feats):
            pos = OFF_GLOBAIS + k
            g_f = (grad_escalar * 0.25) * feat
            if acc_row is not None:
                acc_val = float(acc_row[pos]) + g_f * g_f
                acc_row[pos] = acc_val
                row[pos] += taxa_aprendizado * g_f / math.sqrt(acc_val + 1e-6)
            else:
                row[pos] += taxa_aprendizado * g_f

    def atualizar_estado(
        self,
        meu: int,
        opo: int,
        alvo: float,
        taxa_aprendizado: float,
        adagrad_acc: np.ndarray | None = None,
    ) -> float:
        """Executa um passo de gradiente TD com compartilhamento completo de simetrias."""
        bruto = self.avaliar_bruto(meu, opo)
        pred = math.tanh(max(-20.0, min(20.0, bruto)))
        erro = alvo - pred
        grad_tanh = max(0.05, 1.0 - pred * pred)
        self.aplicar_gradiente_simetrico(meu, opo, erro * grad_tanh, taxa_aprendizado, adagrad_acc)
        return abs(erro)

    def atualizar_partida_td(
        self,
        historico: list[tuple[int, int, int]],
        diferenca_pretas: int,
        taxa_aprendizado: float = 0.04,
        lambd: float = 0.7,
        adagrad_acc: np.ndarray | None = None,
    ) -> float:
        """Executa atualização TD(lambda) reversa ao final de uma partida completa."""
        if not historico:
            return 0.0

        if diferenca_pretas > 0:
            z_pretas = 0.72 + 0.28 * (diferenca_pretas / 64.0)
        elif diferenca_pretas < 0:
            z_pretas = -0.72 + 0.28 * (diferenca_pretas / 64.0)
        else:
            z_pretas = 0.0

        erro_total = 0.0
        alvo_pretas = z_pretas

        for meu, opo, cor in reversed(historico):
            alvo_atual = alvo_pretas if cor == 1 else -alvo_pretas
            erro_total += self.atualizar_estado(
                meu, opo, alvo_atual, taxa_aprendizado, adagrad_acc
            )
            v_atual = self.avaliar(meu, opo)
            v_pretas = v_atual if cor == 1 else -v_atual
            alvo_pretas = (1.0 - lambd) * v_pretas + lambd * alvo_pretas

        return erro_total / len(historico)

    def salvar(self, caminho: str) -> None:
        """Salva todos os pesos N-Tuple v2 compactados em float16 (.npz)."""
        np.savez_compressed(
            caminho,
            pesos_planos=self.pesos_planos.astype(np.float16),
            pesos_globais=self.pesos_globais.astype(np.float32),
            versao=np.array([2], dtype=np.int32),
        )

    def carregar(self, caminho: str) -> bool:
        """Carrega pesos compactados (.npz). Suporta formato v2 contíguo e fallback v1."""
        if not os.path.exists(caminho):
            return False
        dados = np.load(caminho)
        if "pesos_planos" in dados:
            arr = dados["pesos_planos"].astype(np.float32)
            if arr.shape == self.pesos_planos.shape:
                np.copyto(self.pesos_planos, arr)
                if "pesos_globais" in dados:
                    self.pesos_globais[:] = dados["pesos_globais"].astype(np.float32)
                self._atualizar_vistas()
                return True
        return False
