"""Módulo do bot heurístico avançado com busca Alpha-Beta e Bitboards para Othello."""

import time
from Bellminator.motor_bitboard import (
    BIT_PARA_COORD,
    MASCARA_64,
    MASCARA_CANTOS,
    aplicar_jogada,
    contar_estaveis_bordas,
    contar_fronteira,
    jogo_para_bitboards,
    movimentos_legais,
    resolver_fim_de_jogo,
)

# Máscaras posicionais estáticas para avaliação rápida em bitboards
_MASCARA_A = 0x2400810000810024      # Casas de borda boas (A-squares)
_MASCARA_B = 0x1800008181000018      # Casas centrais de borda (B-squares)
_MASCARA_CENTRO = 0x00003C3C3C3C0000 # Região central 4x4
_MASCARA_INTERNA_RUIM = 0x003C424242423C00  # Anel interno próximo às bordas

# Tuplas (bit_canto, bit_x, mascara_c) para ajuste dinâmico de risco nos cantos
_GRUPOS_CANTOS = (
    (1 << 0, 1 << 9, (1 << 1) | (1 << 8)),
    (1 << 7, 1 << 14, (1 << 6) | (1 << 15)),
    (1 << 56, 1 << 49, (1 << 48) | (1 << 57)),
    (1 << 63, 1 << 54, (1 << 55) | (1 << 62)),
)

# Ordem de prioridade estática de casas para ordenação inicial de jogadas
_PRIORIDADE_CASA = (
    120, -25,  20,   5,   5,  20, -25, 120,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
     20,  -5,  15,   3,   3,  15,  -5,  20,
      5,  -5,   3,   3,   3,   3,  -5,   5,
      5,  -5,   3,   3,   3,   3,  -5,   5,
     20,  -5,  15,   3,   3,  15,  -5,  20,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
    120, -25,  20,   5,   5,  20, -25, 120,
)
_PRIO_BIT = {1 << i: _PRIORIDADE_CASA[i] for i in range(64)}


def avaliar_heuristica(meu: int, opo: int) -> float:
    """Função heurística clássica de Othello (cantos, mobilidade, estabilidade e fronteira)."""
    ocupados = meu | opo
    total_pecas = ocupados.bit_count()
    vazios = 64 - total_pecas

    # Diferença de mobilidade (fator mais importante no meio de jogo)
    mob_meu = movimentos_legais(meu, opo).bit_count()
    mob_opo = movimentos_legais(opo, meu).bit_count()

    if mob_meu == 0 and mob_opo == 0:
        diff = meu.bit_count() - opo.bit_count()
        if diff > 0:
            return 10000.0 + diff
        if diff < 0:
            return -10000.0 + diff
        return 0.0

    score_mob = 0.0
    if mob_meu + mob_opo > 0:
        score_mob = 100.0 * (mob_meu - mob_opo) / (mob_meu + mob_opo)

    # Cantos e penalidade dinâmica de casas X e C
    score_cantos = 0.0
    for canto, casa_x, casas_c in _GRUPOS_CANTOS:
        if meu & canto:
            score_cantos += 120.0
            if meu & casa_x:
                score_cantos += 12.0
            score_cantos += 15.0 * (meu & casas_c).bit_count()
        elif opo & canto:
            score_cantos -= 120.0
            if opo & casa_x:
                score_cantos -= 12.0
            score_cantos -= 15.0 * (opo & casas_c).bit_count()
        else:
            # Canto vazio: casas X e C são perigosas
            if meu & casa_x:
                score_cantos -= 55.0
            elif opo & casa_x:
                score_cantos += 55.0
            score_cantos -= 22.0 * (meu & casas_c).bit_count()
            score_cantos += 22.0 * (opo & casas_c).bit_count()

    # Posicional geral (bordas boas vs anel interno)
    score_pos = (
        12.0 * ((meu & _MASCARA_A).bit_count() - (opo & _MASCARA_A).bit_count())
        + 6.0 * ((meu & _MASCARA_B).bit_count() - (opo & _MASCARA_B).bit_count())
        + 4.0 * ((meu & _MASCARA_CENTRO).bit_count() - (opo & _MASCARA_CENTRO).bit_count())
        - 5.0 * ((meu & _MASCARA_INTERNA_RUIM).bit_count() - (opo & _MASCARA_INTERNA_RUIM).bit_count())
    )

    # Estabilidade nas bordas ancoradas em cantos
    est_meu = contar_estaveis_bordas(meu)
    est_opo = contar_estaveis_bordas(opo)
    score_estab = 28.0 * (est_meu - est_opo)

    # Peças de fronteira (evitar exposição excessiva no início/meio)
    mascara_vazios = ~ocupados & MASCARA_64
    front_meu = contar_fronteira(meu, mascara_vazios)
    front_opo = contar_fronteira(opo, mascara_vazios)
    score_fronteira = 0.0
    if front_meu + front_opo > 0:
        score_fronteira = -100.0 * (front_meu - front_opo) / (front_meu + front_opo)

    # Diferença de peças (peso negativo/neutro no início, crescente no final)
    diff_pecas = meu.bit_count() - opo.bit_count()

    # Paridade (jogar por último é vantajoso no final)
    score_paridade = 15.0 if (vazios % 2 == 1) else -15.0

    # Ponderação adaptativa conforme a fase da partida
    if total_pecas < 24:
        return (
            score_cantos
            + 2.4 * score_mob
            + 0.7 * score_fronteira
            + 1.0 * score_pos
            + 0.8 * score_estab
            - 0.5 * diff_pecas
        )
    elif total_pecas < 48:
        return (
            1.1 * score_cantos
            + 2.0 * score_mob
            + 0.5 * score_fronteira
            + 0.8 * score_pos
            + 1.4 * score_estab
            + 0.3 * diff_pecas
            + score_paridade
        )
    else:
        return (
            1.2 * score_cantos
            + 1.2 * score_mob
            + 1.8 * score_estab
            + 3.5 * diff_pecas
            + 1.5 * score_paridade
        )


class JogadorHeuristico:
    """Bot baseado em heurísticas clássicas de Othello com busca Alpha-Beta iterativa."""

    TEMPO_LIMITE = 0.088  # 88 ms (margem segura abaixo do limite de 150 ms)
    VAZIOS_FIM_EXATO = 11

    def __init__(self) -> None:
        self.meu_lado: int = 1
        self.tt: dict[tuple[int, int], tuple[int, int, float, int]] = {}
        self.tt_fim: dict[tuple[int, int], tuple[int, int, int]] = {}
        self._limite_tempo: float = 0.0
        self._nos: int = 0
        self._timeout: bool = False

    def nova_partida(self, jogo, jogador: int, id_oponente=None) -> None:
        self.meu_lado = jogador
        self.tt.clear()
        self.tt_fim.clear()

    def _ordenar_jogadas(self, moves: int, melhor_tt: int) -> list[int]:
        jogadas: list[int] = []
        m = moves
        while m:
            lsb = m & -m
            m ^= lsb
            jogadas.append(lsb)
        jogadas.sort(key=lambda b: 10000 if b == melhor_tt else _PRIO_BIT[b], reverse=True)
        return jogadas

    def _negamax(
        self,
        meu: int,
        opo: int,
        profundidade: int,
        alpha: float,
        beta: float,
        passou: bool,
    ) -> tuple[float, int]:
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
            return avaliar_heuristica(meu, opo), 0

        moves = movimentos_legais(meu, opo)
        if moves == 0:
            if passou:
                diff = meu.bit_count() - opo.bit_count()
                if diff > 0:
                    return 10000.0 + diff, 0
                if diff < 0:
                    return -10000.0 + diff, 0
                return 0.0, 0
            val, _ = self._negamax(opo, meu, profundidade, -beta, -alpha, True)
            return -val, 0

        jogadas = self._ordenar_jogadas(moves, melhor_tt)
        melhor_val = -1e9
        melhor_bit = jogadas[0]

        for idx, lsb in enumerate(jogadas):
            nm, no = aplicar_jogada(meu, opo, lsb)
            if idx == 0:
                val, _ = self._negamax(no, nm, profundidade - 1, -beta, -alpha, False)
                val = -val
            else:
                # Principal Variation Search (janela nula)
                val, _ = self._negamax(no, nm, profundidade - 1, -alpha - 0.01, -alpha, False)
                val = -val
                if not self._timeout and alpha < val < beta:
                    val, _ = self._negamax(no, nm, profundidade - 1, -beta, -alpha, False)
                    val = -val

            if self._timeout:
                return 0.0, 0

            if val > melhor_val:
                melhor_val = val
                melhor_bit = lsb
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        if len(self.tt) > 120000:
            self.tt.clear()
        if melhor_val <= alpha_orig:
            flag = 2
        elif melhor_val >= beta:
            flag = 1
        else:
            flag = 0
        self.tt[chave] = (profundidade, flag, melhor_val, melhor_bit)

        return melhor_val, melhor_bit

    def escolhe_jogada(self, jogo) -> tuple[int, int]:
        inicio = time.perf_counter()
        self._limite_tempo = inicio + self.TEMPO_LIMITE
        self._nos = 0
        self._timeout = False

        meu, opo = jogo_para_bitboards(jogo)
        moves = movimentos_legais(meu, opo)

        # Se houver apenas uma jogada legal, retorna imediatamente
        if moves & (moves - 1) == 0:
            return BIT_PARA_COORD[moves]

        vazios = 64 - (meu | opo).bit_count()

        # Tenta solucionador exato no final da partida
        if vazios <= self.VAZIOS_FIM_EXATO:
            contador = [0]
            _, melhor_exato, timeout_exato = resolver_fim_de_jogo(
                meu, opo, -64, 64, False, self._limite_tempo, time.perf_counter, contador, self.tt_fim
            )
            if not timeout_exato and melhor_exato != 0:
                return BIT_PARA_COORD[melhor_exato]

        # Aprofundamento iterativo (Iterative Deepening)
        melhor_bit = moves & -moves
        for prof in range(1, min(vazios, 16) + 1):
            if time.perf_counter() >= self._limite_tempo:
                break
            _, candidato = self._negamax(meu, opo, prof, -1e9, 1e9, False)
            if not self._timeout and candidato != 0:
                melhor_bit = candidato
            else:
                break

        return BIT_PARA_COORD[melhor_bit]

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_fim(self, jogo_final) -> None:
        pass


def cria_jogador() -> JogadorHeuristico:
    """Cria e retorna uma nova instância do JogadorHeuristico."""
    return JogadorHeuristico()
