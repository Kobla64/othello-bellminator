"""Bot simulador da equipe Jupiter (campeã do 1º turno) para testes locais.

Reproduz as escolhas empíricas canônicas registradas em `log_partidas_jogada.txt`
e utiliza busca heurística com solucionador exato de fim de jogo fora do livro.
"""

import os
import time
import numpy as np

from Bellminator.motor_bitboard import (
    INDICE_PARA_COORD,
    SIMETRIAS_INVERSA,
    estado_canonico,
    jogo_para_bitboards,
    movimentos_legais,
)
from Bellminator.motor_c_wrapper import (
    MOTOR_NATIVO_OK,
    TT_FIM_MASK,
    alocar_tt_fim,
    resolver_fim_nativo,
)
from bots.bot_heuristic import JogadorHeuristico

_DIR_BOTS = os.path.dirname(os.path.abspath(__file__))
CAMINHO_LIVRO_INIMIGOS = os.path.join(_DIR_BOTS, "livro_inimigos.npz")


class BotCloneInimigo:
    """Simulador fiel de um oponente do torneio usando livro empírico + fallback forte."""

    def __init__(self, nome_equipe: str) -> None:
        self.nome_equipe = nome_equipe
        self.livro: dict[tuple[int, int], int] = {}
        if os.path.exists(CAMINHO_LIVRO_INIMIGOS):
            d = np.load(CAMINHO_LIVRO_INIMIGOS)
            k_m = f"{nome_equipe}_m"
            k_o = f"{nome_equipe}_o"
            k_i = f"{nome_equipe}_idx"
            if k_m in d and k_o in d and k_i in d:
                for m_v, o_v, idx_v in zip(d[k_m], d[k_o], d[k_i]):
                    self.livro[(int(m_v), int(o_v))] = int(idx_v)

        self.fallback = JogadorHeuristico()
        self.tt_fim = alocar_tt_fim() if MOTOR_NATIVO_OK else None

    def nova_partida(self, jogo, jogador: int, id_oponente=None) -> None:
        self.fallback.nova_partida(jogo, jogador, id_oponente)
        if self.tt_fim is not None:
            self.tt_fim.fill(0)

    def escolhe_jogada(self, jogo) -> tuple[int, int]:
        meu, opo = jogo_para_bitboards(jogo)
        moves = movimentos_legais(meu, opo)
        if moves & (moves - 1) == 0:
            idx = (moves & -moves).bit_length() - 1
            return INDICE_PARA_COORD[idx]

        # 1. Consulta escolha empírica canônica registrada no 1º turno
        mc, oc, sym = estado_canonico(meu, opo)
        idx_can = self.livro.get((mc, oc))
        if idx_can is not None:
            idx_real = SIMETRIAS_INVERSA[sym][idx_can]
            if (moves >> idx_real) & 1:
                return INDICE_PARA_COORD[idx_real]

        # 2. Fora do livro: usa solucionador exato em C (<= 14 vazios) ou Heurístico
        vazios = 64 - (meu | opo).bit_count()
        if MOTOR_NATIVO_OK and self.tt_fim is not None and vazios <= 14:
            casa, _, _, abortado = resolver_fim_nativo(
                meu, opo, -64, 64, 600_000, self.tt_fim, TT_FIM_MASK
            )
            if not abortado and 0 <= casa < 64 and ((moves >> casa) & 1):
                return INDICE_PARA_COORD[casa]

        return self.fallback.escolhe_jogada(jogo)

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_fim(self, jogo_final) -> None:
        pass


def cria_jogador() -> BotCloneInimigo:
    """Cria e retorna o simulador da equipe Jupiter."""
    return BotCloneInimigo("Jupiter")
