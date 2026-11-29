"""Versão preservada do Bellminator v1 (6 estágios N-Tuple em Python puro) para referência."""

import os
import time
import numpy as np

from Bellminator.motor_bitboard import (
    BIT_PARA_COORD,
    BIT_PARA_INDICE,
    MASCARA_64,
    SIMETRIAS_INDICE,
    aplicar_jogada,
    contar_estaveis_bordas,
    contar_fronteira,
    estado_canonico,
    jogo_para_bitboards,
    movimentos_legais,
    resolver_fim_de_jogo,
)

_DIR_BOTS = os.path.dirname(os.path.abspath(__file__))
CAMINHO_PESOS_V1 = os.path.join(_DIR_BOTS, "pesos_ntuple_v1.npz")

_MULT_DIAG = 0x0101010101010101
_DIAG_PRINC = 0x8040201008040201
_DIAG_ANTI = 0x0102040810204080
_DIAG7_UR = 0x0080402010080402
_DIAG7_LL = 0x4020100804020100
_DIAG7_UL = 0x0001020408102040
_DIAG7_LR = 0x0204081020408000

_B2T8: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(8)) for b in range(256))
_B2T7: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(7)) for b in range(128))
_B2T3: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(3)) for b in range(8))
_B2T3_REV: tuple[int, ...] = tuple(sum(((b >> (2 - k)) & 1) * (3**k) for k in range(3)) for b in range(8))

_PRIO_CASA = (
    120, -25,  20,   5,   5,  20, -25, 120,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
     20,  -5,  15,   3,   3,  15,  -5,  20,
      5,  -5,   3,   3,   3,   3,  -5,   5,
      5,  -5,   3,   3,   3,   3,  -5,   5,
     20,  -5,  15,   3,   3,  15,  -5,  20,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
    120, -25,  20,   5,   5,  20, -25, 120,
)
_PRIO_BIT: dict[int, int] = {1 << i: _PRIO_CASA[i] for i in range(64)}


def _transpor_bb(x: int) -> int:
    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AA
    x = x ^ t ^ (t << 7)
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCC
    x = x ^ t ^ (t << 14)
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0
    return x ^ t ^ (t << 28)


class RedeNTupleV1:
    """Rede N-Tuple de 6 estágios da versão v1 para testes comparativos."""

    def __init__(self) -> None:
        self.borda_2x: list[list[float]] = []
        self.canto_3x3: list[list[float]] = []
        self.linha_2: list[list[float]] = []
        self.linha_3: list[list[float]] = []
        self.linha_4: list[list[float]] = []
        self.diag_8: list[list[float]] = []
        self.diag_7: list[list[float]] = []
        self.pesos_globais: list[list[float]] = []

    def carregar(self, caminho: str) -> bool:
        if not os.path.exists(caminho):
            return False
        dados = np.load(caminho)
        self.borda_2x = dados["borda_2x"].astype(np.float64).tolist()
        self.canto_3x3 = dados["canto_3x3"].astype(np.float64).tolist()
        self.linha_2 = dados["linha_2"].astype(np.float64).tolist()
        self.linha_3 = dados["linha_3"].astype(np.float64).tolist()
        self.linha_4 = dados["linha_4"].astype(np.float64).tolist()
        self.diag_8 = dados["diag_8"].astype(np.float64).tolist()
        self.diag_7 = dados["diag_7"].astype(np.float64).tolist()
        self.pesos_globais = dados["pesos_globais"].astype(np.float64).tolist()
        return True

    def avaliar_bruto(self, meu: int, opo: int) -> float:
        total = (meu | opo).bit_count()
        est = max(0, min(5, (total - 4) // 10))
        mt = _transpor_bb(meu)
        ot = _transpor_bb(opo)

        tb = self.borda_2x[est]
        tc = self.canto_3x3[est]
        tl2 = self.linha_2[est]
        tl3 = self.linha_3[est]
        tl4 = self.linha_4[est]
        td8 = self.diag_8[est]
        td7 = self.diag_7[est]
        wg = self.pesos_globais[est]

        b0 = _B2T8[meu & 0xFF] + 2 * _B2T8[opo & 0xFF] + 6561 * (((meu >> 9) & 1) + 2 * ((opo >> 9) & 1)) + 19683 * (((meu >> 14) & 1) + 2 * ((opo >> 14) & 1))
        b1 = _B2T8[(meu >> 56) & 0xFF] + 2 * _B2T8[(opo >> 56) & 0xFF] + 6561 * (((meu >> 49) & 1) + 2 * ((opo >> 49) & 1)) + 19683 * (((meu >> 54) & 1) + 2 * ((opo >> 54) & 1))
        b2 = _B2T8[mt & 0xFF] + 2 * _B2T8[ot & 0xFF] + 6561 * (((mt >> 9) & 1) + 2 * ((ot >> 9) & 1)) + 19683 * (((mt >> 14) & 1) + 2 * ((ot >> 14) & 1))
        b3 = _B2T8[(mt >> 56) & 0xFF] + 2 * _B2T8[(ot >> 56) & 0xFF] + 6561 * (((mt >> 49) & 1) + 2 * ((ot >> 49) & 1)) + 19683 * (((mt >> 54) & 1) + 2 * ((ot >> 54) & 1))

        c0 = (_B2T3[meu & 7] + 2 * _B2T3[opo & 7]) + 27 * (_B2T3[(meu >> 8) & 7] + 2 * _B2T3[(opo >> 8) & 7]) + 729 * (_B2T3[(meu >> 16) & 7] + 2 * _B2T3[(opo >> 16) & 7])
        c1 = (_B2T3_REV[(meu >> 5) & 7] + 2 * _B2T3_REV[(opo >> 5) & 7]) + 27 * (_B2T3_REV[(meu >> 13) & 7] + 2 * _B2T3_REV[(opo >> 13) & 7]) + 729 * (_B2T3_REV[(meu >> 21) & 7] + 2 * _B2T3_REV[(opo >> 21) & 7])
        c2 = (_B2T3[(meu >> 56) & 7] + 2 * _B2T3[(opo >> 56) & 7]) + 27 * (_B2T3[(meu >> 48) & 7] + 2 * _B2T3[(opo >> 48) & 7]) + 729 * (_B2T3[(meu >> 40) & 7] + 2 * _B2T3[(opo >> 40) & 7])
        c3 = (_B2T3_REV[(meu >> 61) & 7] + 2 * _B2T3_REV[(opo >> 61) & 7]) + 27 * (_B2T3_REV[(meu >> 53) & 7] + 2 * _B2T3_REV[(opo >> 53) & 7]) + 729 * (_B2T3_REV[(meu >> 45) & 7] + 2 * _B2T3_REV[(opo >> 45) & 7])

        soma = (
            tb[b0] + tb[b1] + tb[b2] + tb[b3]
            + tc[c0] + tc[c1] + tc[c2] + tc[c3]
            + tl2[_B2T8[(meu >> 8) & 0xFF] + 2 * _B2T8[(opo >> 8) & 0xFF]]
            + tl2[_B2T8[(meu >> 48) & 0xFF] + 2 * _B2T8[(opo >> 48) & 0xFF]]
            + tl2[_B2T8[(mt >> 8) & 0xFF] + 2 * _B2T8[(ot >> 8) & 0xFF]]
            + tl2[_B2T8[(mt >> 48) & 0xFF] + 2 * _B2T8[(ot >> 48) & 0xFF]]
            + tl3[_B2T8[(meu >> 16) & 0xFF] + 2 * _B2T8[(opo >> 16) & 0xFF]]
            + tl3[_B2T8[(meu >> 40) & 0xFF] + 2 * _B2T8[(opo >> 40) & 0xFF]]
            + tl3[_B2T8[(mt >> 16) & 0xFF] + 2 * _B2T8[(ot >> 16) & 0xFF]]
            + tl3[_B2T8[(mt >> 40) & 0xFF] + 2 * _B2T8[(ot >> 40) & 0xFF]]
            + tl4[_B2T8[(meu >> 24) & 0xFF] + 2 * _B2T8[(opo >> 24) & 0xFF]]
            + tl4[_B2T8[(meu >> 32) & 0xFF] + 2 * _B2T8[(opo >> 32) & 0xFF]]
            + tl4[_B2T8[(mt >> 24) & 0xFF] + 2 * _B2T8[(ot >> 24) & 0xFF]]
            + tl4[_B2T8[(mt >> 32) & 0xFF] + 2 * _B2T8[(ot >> 32) & 0xFF]]
            + td8[_B2T8[(((meu & _DIAG_PRINC) * _MULT_DIAG) & MASCARA_64) >> 56] + 2 * _B2T8[(((opo & _DIAG_PRINC) * _MULT_DIAG) & MASCARA_64) >> 56]]
            + td8[_B2T8[(((meu & _DIAG_ANTI) * _MULT_DIAG) & MASCARA_64) >> 56] + 2 * _B2T8[(((opo & _DIAG_ANTI) * _MULT_DIAG) & MASCARA_64) >> 56]]
            + td7[_B2T7[(((meu & _DIAG7_UR) * _MULT_DIAG) & MASCARA_64) >> 57] + 2 * _B2T7[(((opo & _DIAG7_UR) * _MULT_DIAG) & MASCARA_64) >> 57]]
            + td7[_B2T7[(((meu & _DIAG7_LL) * _MULT_DIAG) & MASCARA_64) >> 56] + 2 * _B2T7[(((opo & _DIAG7_LL) * _MULT_DIAG) & MASCARA_64) >> 56]]
            + td7[_B2T7[(((meu & _DIAG7_UL) * _MULT_DIAG) & MASCARA_64) >> 56] + 2 * _B2T7[(((opo & _DIAG7_UL) * _MULT_DIAG) & MASCARA_64) >> 56]]
            + td7[_B2T7[(((meu & _DIAG7_LR) * _MULT_DIAG) & MASCARA_64) >> 57] + 2 * _B2T7[(((opo & _DIAG7_LR) * _MULT_DIAG) & MASCARA_64) >> 57]]
        )

        mob_m = movimentos_legais(meu, opo).bit_count()
        mob_o = movimentos_legais(opo, meu).bit_count()
        mob = (mob_m - mob_o) / (mob_m + mob_o + 2.0)
        est_v = (contar_estaveis_bordas(meu) - contar_estaveis_bordas(opo)) / 16.0
        vaz = ~(meu | opo) & MASCARA_64
        fr_m = contar_fronteira(meu, vaz)
        fr_o = contar_fronteira(opo, vaz)
        front = (fr_o - fr_m) / (fr_m + fr_o + 2.0)
        par = 1.0 if (vaz.bit_count() & 1) else -1.0

        return soma + wg[0] * mob + wg[1] * est_v + wg[2] * front + wg[3] * par + wg[4]


class BellminatorV1Player:
    """Agente Bellminator v1 original para testes A/B."""

    TEMPO_LIMITE_JOGADA = 0.088
    VAZIOS_FIM_EXATO = 11

    def __init__(self) -> None:
        self.meu_lado: int = 1
        self.id_oponente_atual: str = ""
        self.rede = RedeNTupleV1()
        self.rede.carregar(CAMINHO_PESOS_V1)
        self.tt: dict[tuple[int, int], tuple[int, int, float, int]] = {}
        self.tt_fim: dict[tuple[int, int], tuple[int, int, int]] = {}
        self.killers: list[int] = [0] * 32
        self._limite_tempo: float = 0.0
        self._nos: int = 0
        self._timeout: bool = False
        self._memoria_aberturas: dict[tuple[str, int, int, int], list[float]] = {}
        self._lances_abertura_partida: list[tuple[int, int, int]] = []

    def nova_partida(self, jogo, jogador: int, id_oponente=None) -> None:
        self.meu_lado = jogador
        self.id_oponente_atual = str(id_oponente) if id_oponente is not None else "desconhecido"
        self.tt.clear()
        self.tt_fim.clear()
        self.killers = [0] * 32
        self._lances_abertura_partida = []

    def _ordenar_jogadas(self, moves: int, melhor_tt: int, killer: int) -> list[int]:
        jogadas: list[int] = []
        m = moves
        while m:
            lsb = m & -m
            m ^= lsb
            jogadas.append(lsb)
        jogadas.sort(key=lambda b: 20000 if b == melhor_tt else (10000 if b == killer else _PRIO_BIT[b]), reverse=True)
        return jogadas

    def _negamax_pvs(self, meu: int, opo: int, profundidade: int, ply: int, alpha: float, beta: float, passou: bool) -> tuple[float, int]:
        self._nos += 1
        if (self._nos & 255) == 0 and time.perf_counter() >= self._limite_tempo:
            self._timeout = True
            return 0.0, 0
        chave = (meu, opo)
        alpha_orig = alpha
        melhor_tt = 0
        entrada = self.tt.get(chave)
        if entrada is not None:
            prof_tt, flag_tt, val_tt, melhor_tt = entrada
            if prof_tt >= profundidade:
                if flag_tt == 0:
                    return val_tt, melhor_tt
                if flag_tt == 1 and val_tt > alpha:
                    alpha = val_tt
                elif flag_tt == 2 and val_tt < beta:
                    beta = val_tt
                if alpha >= beta:
                    return val_tt, melhor_tt
        if profundidade == 0:
            return self.rede.avaliar_bruto(meu, opo), 0
        moves = movimentos_legais(meu, opo)
        if moves == 0:
            if passou:
                diff = meu.bit_count() - opo.bit_count()
                return (500.0 + diff, 0) if diff > 0 else ((-500.0 + diff, 0) if diff < 0 else (0.0, 0))
            val, _ = self._negamax_pvs(opo, meu, profundidade, ply + 1, -beta, -alpha, True)
            return -val, 0
        killer = self.killers[ply] if ply < 32 else 0
        jogadas = self._ordenar_jogadas(moves, melhor_tt, killer)
        melhor_val = -1e9
        melhor_bit = jogadas[0]
        for idx, lsb in enumerate(jogadas):
            nm, no = aplicar_jogada(meu, opo, lsb)
            if idx == 0:
                val, _ = self._negamax_pvs(no, nm, profundidade - 1, ply + 1, -beta, -alpha, False)
                val = -val
            else:
                val, _ = self._negamax_pvs(no, nm, profundidade - 1, ply + 1, -alpha - 1e-4, -alpha, False)
                val = -val
                if not self._timeout and alpha < val < beta:
                    val, _ = self._negamax_pvs(no, nm, profundidade - 1, ply + 1, -beta, -alpha, False)
                    val = -val
            if self._timeout:
                return 0.0, 0
            if val > melhor_val:
                melhor_val, melhor_bit = val, lsb
            if val > alpha:
                alpha = val
            if alpha >= beta:
                if ply < 32:
                    self.killers[ply] = lsb
                break
        if len(self.tt) > 120000:
            self.tt.clear()
        flag = 2 if melhor_val <= alpha_orig else (1 if melhor_val >= beta else 0)
        self.tt[chave] = (profundidade, flag, melhor_val, melhor_bit)
        return melhor_val, melhor_bit

    def escolhe_jogada(self, jogo) -> tuple[int, int]:
        inicio = time.perf_counter()
        self._limite_tempo = inicio + self.TEMPO_LIMITE_JOGADA
        self._nos = 0
        self._timeout = False
        meu, opo = jogo_para_bitboards(jogo)
        moves = movimentos_legais(meu, opo)
        if moves & (moves - 1) == 0:
            return BIT_PARA_COORD[moves]
        total_pecas = (meu | opo).bit_count()
        vazios = 64 - total_pecas
        if vazios <= self.VAZIOS_FIM_EXATO:
            contador = [0]
            _, melhor_exato, timeout_exato = resolver_fim_de_jogo(
                meu, opo, -64, 64, False, self._limite_tempo, time.perf_counter, contador, self.tt_fim
            )
            if not timeout_exato and melhor_exato != 0:
                return BIT_PARA_COORD[melhor_exato]
        meu_can, opo_can, sym = estado_canonico(meu, opo) if total_pecas <= 16 else (0, 0, 0)
        usar_memoria = total_pecas <= 16 and len(self._memoria_aberturas) > 0
        melhor_bit = moves & -moves
        jogadas_raiz = self._ordenar_jogadas(moves, 0, 0)
        for prof in range(1, min(vazios, 14) + 1):
            if time.perf_counter() >= self._limite_tempo:
                break
            melhor_prof_val = -1e9
            melhor_prof_bit = jogadas_raiz[0]
            alpha, beta, completa = -1e9, 1e9, True
            for idx, lsb in enumerate(jogadas_raiz):
                nm, no = aplicar_jogada(meu, opo, lsb)
                if prof == 1:
                    val = -self.rede.avaliar_bruto(no, nm)
                elif idx == 0:
                    v, _ = self._negamax_pvs(no, nm, prof - 1, 1, -beta, -alpha, False)
                    val = -v
                else:
                    v, _ = self._negamax_pvs(no, nm, prof - 1, 1, -alpha - 1e-4, -alpha, False)
                    val = -v
                    if not self._timeout and alpha < val < beta:
                        v, _ = self._negamax_pvs(no, nm, prof - 1, 1, -beta, -alpha, False)
                        val = -v
                if self._timeout:
                    completa = False
                    break
                if usar_memoria:
                    idx_can = SIMETRIAS_INDICE[sym][BIT_PARA_INDICE[lsb]]
                    stat = self._memoria_aberturas.get((self.id_oponente_atual, meu_can, opo_can, idx_can))
                    if stat is not None and stat[1] >= 1.0:
                        val += 0.12 * (stat[0] / stat[1])
                if val > melhor_prof_val:
                    melhor_prof_val, melhor_prof_bit = val, lsb
                if val > alpha:
                    alpha = val
            if completa:
                melhor_bit = melhor_prof_bit
                if melhor_bit in jogadas_raiz:
                    jogadas_raiz.remove(melhor_bit)
                    jogadas_raiz.insert(0, melhor_bit)
            else:
                break
        if total_pecas <= 16:
            idx_can = SIMETRIAS_INDICE[sym][BIT_PARA_INDICE[melhor_bit]]
            self._lances_abertura_partida.append((meu_can, opo_can, idx_can))
        return BIT_PARA_COORD[melhor_bit]

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_fim(self, jogo_final) -> None:
        if not self._lances_abertura_partida:
            return
        try:
            diff = jogo_final.placar(self.meu_lado) - jogo_final.placar(-self.meu_lado)
            recompensa = (1.0 + 0.25 * (diff / 64.0)) if diff > 0 else ((-1.0 + 0.25 * (diff / 64.0)) if diff < 0 else 0.0)
            for meu_can, opo_can, idx_can in self._lances_abertura_partida:
                chave = (self.id_oponente_atual, meu_can, opo_can, idx_can)
                stat = self._memoria_aberturas.get(chave)
                if stat is None:
                    self._memoria_aberturas[chave] = [recompensa, 1.0]
                else:
                    stat[0] += recompensa
                    stat[1] += 1.0
        except Exception:
            pass


def cria_jogador() -> BellminatorV1Player:
    """Cria e retorna uma nova instância do Bellminator v1 (referência)."""
    return BellminatorV1Player()
