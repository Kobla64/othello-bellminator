"""Módulo do jogador Bellminator para o jogo Othello."""

import numpy as np


class BellminatorPlayer:
    """Implementação do jogador Bellminator."""

    def __init__(self):
        self.meu_lado = 0

    def nova_partida(self, jogo, jogador, id_oponente=None):
        self.meu_lado = jogador

    def escolhe_jogada(self, jogo):
        jogadas = jogo.jogadas_legais()
        # Jogada provisória (posteriormente será implementado MCTS / rede neural)
        return jogadas[0]

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois):
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois):
        pass

    def informa_fim(self, jogo_final):
        pass


def cria_jogador():
    """Cria e retorna uma nova instância do jogador Bellminator."""
    return BellminatorPlayer()
