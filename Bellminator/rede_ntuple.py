"""Rede N-Tuple Simétrica multi-estágio com Aprendizado por Diferença Temporal TD(lambda).

Implementação otimizada com extração direta via Bitboards de 64 bits (base 3),
alcançando dezenas de milhares de avaliações por segundo em Python puro.
"""

import math
import os
import numpy as np

from Bellminator.motor_bitboard import (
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

# Tabelas de conversão rápida: byte (8 bits) -> inteiro em base 3
_B2T8: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(8)) for b in range(256))
_B2T7: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(7)) for b in range(128))
_B2T3: tuple[int, ...] = tuple(sum(((b >> k) & 1) * (3**k) for k in range(3)) for b in range(8))
_B2T3_REV: tuple[int, ...] = tuple(sum(((b >> (2 - k)) & 1) * (3**k) for k in range(3)) for b in range(8))

# Número de estágios da partida (baseado na contagem de peças no tabuleiro)
NUM_ESTAGIOS = 6

# Tamanhos das tabelas de cada padrão (base 3)
TAM_BORDA_2X = 3**10  # 59.049
TAM_CANTO_3X3 = 3**9  # 19.683
TAM_LINHA_8 = 3**8    #  6.561
TAM_DIAG_7 = 3**7     #  2.187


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
        # Transpõe matriz 3x3: (r, c) -> (c, r)
        t_idx = 0
        pot = 1
        for r in range(3):
            for c in range(3):
                t_idx += cel[c * 3 + r] * pot
                pot *= 3
        espelho[idx] = t_idx
    return tuple(espelho)


# Tabelas de simetria pré-calculadas sob demanda (usadas no treinamento TD)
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
    """Rede N-Tuple multi-estágio para avaliação de posições de Othello."""

    def __init__(self) -> None:
        # Listas Python (indexação muito mais rápida que numpy para acessos escalares)
        self.borda_2x: list[list[float]] = [[0.0] * TAM_BORDA_2X for _ in range(NUM_ESTAGIOS)]
        self.canto_3x3: list[list[float]] = [[0.0] * TAM_CANTO_3X3 for _ in range(NUM_ESTAGIOS)]
        self.linha_2: list[list[float]] = [[0.0] * TAM_LINHA_8 for _ in range(NUM_ESTAGIOS)]
        self.linha_3: list[list[float]] = [[0.0] * TAM_LINHA_8 for _ in range(NUM_ESTAGIOS)]
        self.linha_4: list[list[float]] = [[0.0] * TAM_LINHA_8 for _ in range(NUM_ESTAGIOS)]
        self.diag_8: list[list[float]] = [[0.0] * TAM_LINHA_8 for _ in range(NUM_ESTAGIOS)]
        self.diag_7: list[list[float]] = [[0.0] * TAM_DIAG_7 for _ in range(NUM_ESTAGIOS)]
        # Pesos lineares aprendidos: [mobilidade, estabilidade, fronteira, paridade, vies]
        self.pesos_globais: list[list[float]] = [
            [0.35, 0.20, 0.10, 0.05, 0.0] for _ in range(NUM_ESTAGIOS)
        ]

    @staticmethod
    def estagio(meu: int, opo: int) -> int:
        """Retorna o estágio (0..5) de acordo com o número total de peças."""
        total = (meu | opo).bit_count()
        idx = (total - 4) // 10
        if idx < 0:
            return 0
        if idx >= NUM_ESTAGIOS:
            return NUM_ESTAGIOS - 1
        return idx

    @staticmethod
    def extrair_indices(meu: int, opo: int) -> tuple[
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int, int, int],
        tuple[int, int],
        tuple[int, int, int, int],
    ]:
        """Extrai todos os 26 índices de padrões N-Tuple diretamente dos bitboards."""
        b2t8 = _B2T8
        b2t7 = _B2T7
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

        return (b0, b1, b2, b3), (c0, c1, c2, c3), l2, l3, l4, (d8_0, d8_1), d7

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
        """Retorna a soma linear bruta (sem tanh) da Rede N-Tuple para busca rápida."""
        est = self.estagio(meu, opo)
        b_idx, c_idx, l2_idx, l3_idx, l4_idx, d8_idx, d7_idx = self.extrair_indices(meu, opo)

        tb = self.borda_2x[est]
        tc = self.canto_3x3[est]
        tl2 = self.linha_2[est]
        tl3 = self.linha_3[est]
        tl4 = self.linha_4[est]
        td8 = self.diag_8[est]
        td7 = self.diag_7[est]
        wg = self.pesos_globais[est]

        soma = (
            tb[b_idx[0]] + tb[b_idx[1]] + tb[b_idx[2]] + tb[b_idx[3]]
            + tc[c_idx[0]] + tc[c_idx[1]] + tc[c_idx[2]] + tc[c_idx[3]]
            + tl2[l2_idx[0]] + tl2[l2_idx[1]] + tl2[l2_idx[2]] + tl2[l2_idx[3]]
            + tl3[l3_idx[0]] + tl3[l3_idx[1]] + tl3[l3_idx[2]] + tl3[l3_idx[3]]
            + tl4[l4_idx[0]] + tl4[l4_idx[1]] + tl4[l4_idx[2]] + tl4[l4_idx[3]]
            + td8[d8_idx[0]] + td8[d8_idx[1]]
            + td7[d7_idx[0]] + td7[d7_idx[1]] + td7[d7_idx[2]] + td7[d7_idx[3]]
        )

        mob, stab, front, par = self.extrair_features_globais(meu, opo)
        soma += wg[0] * mob + wg[1] * stab + wg[2] * front + wg[3] * par + wg[4]
        return soma

    def avaliar(self, meu: int, opo: int) -> float:
        """Retorna o valor da posição em [-1.0, +1.0] sob a perspectiva de `meu`."""
        bruto = self.avaliar_bruto(meu, opo)
        if bruto > 20.0:
            return 1.0
        if bruto < -20.0:
            return -1.0
        return math.tanh(bruto)

    def atualizar_estado(self, meu: int, opo: int, alvo: float, taxa_aprendizado: float) -> float:
        """Executa um passo de gradiente TD com compartilhamento completo de simetrias.

        Retorna o erro absoluto |alvo - predicao|.
        """
        est = self.estagio(meu, opo)
        b_idx, c_idx, l2_idx, l3_idx, l4_idx, d8_idx, d7_idx = self.extrair_indices(meu, opo)
        mob, stab, front, par = self.extrair_features_globais(meu, opo)

        tb = self.borda_2x[est]
        tc = self.canto_3x3[est]
        tl2 = self.linha_2[est]
        tl3 = self.linha_3[est]
        tl4 = self.linha_4[est]
        td8 = self.diag_8[est]
        td7 = self.diag_7[est]
        wg = self.pesos_globais[est]

        soma = (
            tb[b_idx[0]] + tb[b_idx[1]] + tb[b_idx[2]] + tb[b_idx[3]]
            + tc[c_idx[0]] + tc[c_idx[1]] + tc[c_idx[2]] + tc[c_idx[3]]
            + tl2[l2_idx[0]] + tl2[l2_idx[1]] + tl2[l2_idx[2]] + tl2[l2_idx[3]]
            + tl3[l3_idx[0]] + tl3[l3_idx[1]] + tl3[l3_idx[2]] + tl3[l3_idx[3]]
            + tl4[l4_idx[0]] + tl4[l4_idx[1]] + tl4[l4_idx[2]] + tl4[l4_idx[3]]
            + td8[d8_idx[0]] + td8[d8_idx[1]]
            + td7[d7_idx[0]] + td7[d7_idx[1]] + td7[d7_idx[2]] + td7[d7_idx[3]]
            + wg[0] * mob + wg[1] * stab + wg[2] * front + wg[3] * par + wg[4]
        )

        pred = math.tanh(max(-20.0, min(20.0, soma)))
        erro = alvo - pred
        # Derivada da tanh com piso mínimo para evitar saturação total no treinamento
        grad_tanh = max(0.05, 1.0 - pred * pred)
        # Normaliza passo pelo número de padrões ativos (~26)
        delta = (taxa_aprendizado / 28.0) * erro * grad_tanh

        sim = _obter_simetrias()
        sim_b = sim["borda_2x"]
        sim_c = sim["canto_3x3"]
        sim_8 = sim["linha_8"]
        sim_7 = sim["diag_7"]

        # Atualiza cada padrão e seu espelho simétrico (garante simetria 8-fold exata)
        for idx in b_idx:
            tb[idx] += delta
            s_idx = sim_b[idx]
            if s_idx != idx:
                tb[s_idx] += delta
        for idx in c_idx:
            tc[idx] += delta
            s_idx = sim_c[idx]
            if s_idx != idx:
                tc[s_idx] += delta
        for idx in l2_idx:
            tl2[idx] += delta
            s_idx = sim_8[idx]
            if s_idx != idx:
                tl2[s_idx] += delta
        for idx in l3_idx:
            tl3[idx] += delta
            s_idx = sim_8[idx]
            if s_idx != idx:
                tl3[s_idx] += delta
        for idx in l4_idx:
            tl4[idx] += delta
            s_idx = sim_8[idx]
            if s_idx != idx:
                tl4[s_idx] += delta
        for idx in d8_idx:
            td8[idx] += delta
            s_idx = sim_8[idx]
            if s_idx != idx:
                td8[s_idx] += delta
        for idx in d7_idx:
            td7[idx] += delta
            s_idx = sim_7[idx]
            if s_idx != idx:
                td7[s_idx] += delta

        # Atualiza pesos lineares globais
        delta_g = (taxa_aprendizado * 0.25) * erro * grad_tanh
        wg[0] += delta_g * mob
        wg[1] += delta_g * stab
        wg[2] += delta_g * front
        wg[3] += delta_g * par
        wg[4] += delta_g * 0.2

        return abs(erro)

    def atualizar_partida_td(
        self,
        historico: list[tuple[int, int, int]],
        diferenca_pretas: int,
        taxa_aprendizado: float = 0.04,
        lambd: float = 0.7,
    ) -> float:
        """Executa atualização TD(lambda) reversa ao final de uma partida completa.

        Args:
            historico: Lista de (meu_bb, opo_bb, cor_da_vez) em ordem cronológica.
            diferenca_pretas: Placar final (peças pretas - peças brancas).
            taxa_aprendizado: Taxa de aprendizado alpha.
            lambd: Fator lambda de combinação entre TD(0) e Monte Carlo (0..1).
        """
        if not historico:
            return 0.0

        # Alvo final combina resultado (vitória/derrota) e saldo de peças (critério de desempate!)
        if diferenca_pretas > 0:
            z_pretas = 0.72 + 0.28 * (diferenca_pretas / 64.0)
        elif diferenca_pretas < 0:
            z_pretas = -0.72 + 0.28 * (diferenca_pretas / 64.0)
        else:
            z_pretas = 0.0

        erro_total = 0.0
        # Alvo recursivo lambda-return de trás para frente
        alvo_pretas = z_pretas

        for meu, opo, cor in reversed(historico):
            # Perspectiva do jogador da vez naquele estado
            alvo_atual = alvo_pretas if cor == 1 else -alvo_pretas
            erro_total += self.atualizar_estado(meu, opo, alvo_atual, taxa_aprendizado)

            # Atualiza alvo TD(lambda) para o passo anterior usando a nova estimativa
            v_atual = self.avaliar(meu, opo)
            v_pretas = v_atual if cor == 1 else -v_atual
            alvo_pretas = (1.0 - lambd) * v_pretas + lambd * alvo_pretas

        return erro_total / len(historico)

    def salvar(self, caminho: str) -> None:
        """Salva todos os pesos N-Tuple compactados em float16 (.npz)."""
        np.savez_compressed(
            caminho,
            borda_2x=np.asarray(self.borda_2x, dtype=np.float16),
            canto_3x3=np.asarray(self.canto_3x3, dtype=np.float16),
            linha_2=np.asarray(self.linha_2, dtype=np.float16),
            linha_3=np.asarray(self.linha_3, dtype=np.float16),
            linha_4=np.asarray(self.linha_4, dtype=np.float16),
            diag_8=np.asarray(self.diag_8, dtype=np.float16),
            diag_7=np.asarray(self.diag_7, dtype=np.float16),
            pesos_globais=np.asarray(self.pesos_globais, dtype=np.float32),
        )

    def carregar(self, caminho: str) -> bool:
        """Carrega pesos compactados (.npz). Retorna True se carregou com sucesso."""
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
