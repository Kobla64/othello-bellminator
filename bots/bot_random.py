"""Módulo do bot aleatório para o jogo Othello."""

import numpy as np


class JogadorAleatorio:
    """Jogador de referência que seleciona jogadas válidas aleatoriamente."""

    def __init__(self):
        pass

    def nova_partida(self, jogo, jogador, id_oponente=None):
        pass

    def escolhe_jogada(self, jogo):
        jogadas_possiveis = jogo.jogadas_legais()
        indice = int(np.random.choice(len(jogadas_possiveis)))
        return jogadas_possiveis[indice]

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois):
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois):
        pass

    def informa_fim(self, jogo_final):
        pass


def cria_jogador():
    """Cria e retorna uma nova instância do JogadorAleatorio."""
    return JogadorAleatorio()
