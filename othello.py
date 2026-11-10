# @title CLASSE OTHELLO
import copy
import numpy as np


class Othello:
    direcoes_captura = [
        (-1, -1), (-1, 0), (-1, +1),
        (0, -1),           (0, +1),
        (+1, -1), (+1, 0), (+1, +1)
    ]

    def __init__(self, outro=None):
        self._cols: int = 8
        self._lins: int = 8
        self._jogador_atual: int = 1
        self._tabuleiro: list[list[int]] = []
        self._terminou: bool = False
        self._placar: list[int] = [2, 2]
        self._capturas: list[list[list[list[tuple[int, int]]]]] = []
        self._jogadas_legais: set[tuple[int, int]] = set()

        if outro is not None:  # Construtor de cópia
            self._cols = outro._cols
            self._lins = outro._lins
            self._jogador_atual = outro._jogador_atual
            self._tabuleiro = copy.deepcopy(outro._tabuleiro)
            self._terminou = outro._terminou
            self._placar = list(outro._placar)
            self._capturas = copy.deepcopy(outro._capturas)
            self._jogadas_legais = set(outro._jogadas_legais)
        else:  # Novo jogo
            self._reset()

    def _reset(self):
        self._jogador_atual = 1
        self._tabuleiro = [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, -1, 1, 0, 0, 0],
            [0, 0, 0, 1, -1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0]
        ]
        self._terminou = False
        self._placar = [2, 2]
        self._capturas = []
        self._jogadas_legais = set()
        self._atualiza_capturas_e_jogadas_legais()

    def dim(self):
        return (self._cols, self._lins)

    def jogador_atual(self):
        self._checa_estado_atualizado()
        return self._jogador_atual

    # Retorna o conteúdo do tabuleiro em uma posicao
    def posicao(self, posicao):
        return self._tabuleiro[posicao[0]][posicao[1]]

    # Retorna uma cópia do tabuleiro
    def tabuleiro(self):
        return np.array(self._tabuleiro, dtype=np.int8)

    def placar(self, jogador):
        return self._placar[(1 + jogador) // 2]

    # Garante que o estado está atualizado caso necessário
    def _checa_estado_atualizado(self):
        if not self._jogadas_legais and not self._terminou:
            self._atualiza_capturas_e_jogadas_legais()
            if len(self._jogadas_legais) == 0:
                self._jogador_atual = -self._jogador_atual
                self._atualiza_capturas_e_jogadas_legais()
                if len(self._jogadas_legais) == 0:
                    self._terminou = True

    # Verdadeiro se o jogo terminou, falso caso contrário
    def terminou(self):
        self._checa_estado_atualizado()
        return self._terminou

    # Verifica se uma determinada posicao é valida
    def posicao_valida(self, posicao):
        return 0 <= posicao[0] < self._lins and 0 <= posicao[1] < self._cols

    # Retorna a lista de capturas em uma determinada direção
    def _lista_de_capturas(self, posicao, direcao, jogador):
        posicoes = []
        lin = posicao[0] + direcao[0]
        col = posicao[1] + direcao[1]
        while self.posicao_valida((lin, col)) and self.posicao((lin, col)) == -jogador:
            posicoes.append((lin, col))
            lin += direcao[0]
            col += direcao[1]
        return posicoes if self.posicao_valida((lin, col)) and self.posicao((lin, col)) == jogador else []

    # Atualiza a lista de jogadas legais
    def _atualiza_capturas_e_jogadas_legais(self):
        self._jogadas_legais = set()
        self._capturas = []
        for i in range(self._lins):
            self._capturas.append([])
            for j in range(self._cols):
                cap_possivel = False
                if self._tabuleiro[i][j] == 0:
                    self._capturas[-1].append([])
                    for d in Othello.direcoes_captura:
                        self._capturas[-1][-1].append(self._lista_de_capturas((i, j), d, self._jogador_atual))
                        cap_possivel = cap_possivel or len(self._capturas[-1][-1][-1]) > 0
                else:
                    self._capturas[-1].append([[] for _ in Othello.direcoes_captura])
                if cap_possivel:
                    self._jogadas_legais.add((i, j))

    # Verifica se uma jogada é legal
    def jogada_legal(self, jogada):
        self._checa_estado_atualizado()
        return jogada in self._jogadas_legais

    # Retorna o conjunto de jogadas legais
    def jogadas_legais(self):
        self._checa_estado_atualizado()
        return list(self._jogadas_legais)

    # Processa a captura de peças após uma jogada com base em listas de capturas
    def _processa_captura_pecas(self, listas_de_capturas):
        for lista_capturas in listas_de_capturas:
            for pi, pj in lista_capturas:
                self._tabuleiro[pi][pj] = self._jogador_atual
                self._placar[(1 + self._jogador_atual) // 2] += 1
                self._placar[(1 - self._jogador_atual) // 2] -= 1

    # Aplica uma jogada. Precisa de uma lista de capturas a ser executada
    def _aplica_jogada(self, jogada, listas_de_capturas):
        self._tabuleiro[jogada[0]][jogada[1]] = self._jogador_atual
        self._placar[(1 + self._jogador_atual) // 2] += 1
        self._processa_captura_pecas(listas_de_capturas)
        self._jogador_atual = -self._jogador_atual
        self._atualiza_capturas_e_jogadas_legais()
        # Verifica se jogador atual tem jogadas disponíveis
        if len(self._jogadas_legais) == 0:
            # Troca de jogador
            self._jogador_atual = -self._jogador_atual
            self._atualiza_capturas_e_jogadas_legais()
            # Jogo terminou?
            if len(self._jogadas_legais) == 0:
                self._terminou = True

    # Aplica jogada
    # Retorna um novo jogo
    def joga(self, jogada):
        self._checa_estado_atualizado()
        if self._terminou:
            raise RuntimeError("Jogo encerrado")
        if not self.jogada_legal(jogada):
            raise RuntimeError("Jogada Ilegal")
        # Clona jogo atual
        novo_jogo = Othello(self)
        novo_jogo._aplica_jogada(jogada, self._capturas[jogada[0]][jogada[1]])
        return novo_jogo
