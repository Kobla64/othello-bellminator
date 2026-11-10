"""Módulo de proxies e utilitários de confronto para o jogo Othello."""

import ctypes
import threading
from contextlib import nullcontext
from typing import Any
import numpy as np

from othello import Othello

__all__ = [
    "Othello",
    "JogadorProxy",
    "ErroJogador",
    "ErroJogadorTimeout",
    "JogadorAleatorio",
    "compara_ais"
]


# ==============================================================================
# CLASSE DE EXCEÇÕES E PROXY PARA JOGADORES
# ==============================================================================

class ErroJogador(Exception):
    """Exceção levantada quando ocorre um erro interno na execução do jogador."""
    pass


class ErroJogadorTimeout(ErroJogador):
    """Exceção levantada quando o jogador excede o tempo limite permitido."""
    pass


class JogadorProxy:
    """Encapsula a execução de um jogador em thread separada com controle de timeout."""

    timeout_criacao = 1.0
    timeout_nova_partida = 0.15
    timeout_jogada = 0.15
    timeout_notificacao_jogada = 0.15
    timeout_notificacao_fim = 3.0
    timeout_kill = 0.1

    @classmethod
    def _thread_func_wrapper(cls, func, ret, args):
        try:
            res = func(*args)
        except Exception as ex:
            ret[1] = ex
        else:
            ret[0] = res

    def _exec_thread(self, func, timeout, *args) -> Any:
        result: list[Any] = [None, None]
        thread = threading.Thread(target=JogadorProxy._thread_func_wrapper, args=(func, result, args))
        thread.start()
        thread.join(timeout=timeout)
        if thread.is_alive():
            if thread.ident is not None:
                ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_ulong(thread.ident),
                    ctypes.py_object(SystemExit)
                )
            thread.join(timeout=JogadorProxy.timeout_kill)
            raise ErroJogadorTimeout()
        if result[1] is not None:
            raise ErroJogador from result[1]
        return result[0]

    def __init__(self, modulo: Any):
        if hasattr(modulo, "cria_jogador"):
            cria_func = modulo.cria_jogador
        elif callable(modulo):
            cria_func = modulo
        else:
            raise ErroJogador("Jogador ou módulo de criação inválido")
        self._jogador: Any = self._exec_thread(cria_func, JogadorProxy.timeout_criacao)

    def nova_partida(self, jogo, jogador, id_oponente=None):
        return self._exec_thread(self._jogador.nova_partida, JogadorProxy.timeout_nova_partida, jogo, jogador, id_oponente)

    def escolhe_jogada(self, jogo):
        return self._exec_thread(self._jogador.escolhe_jogada, JogadorProxy.timeout_jogada, jogo)

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois):
        return self._exec_thread(self._jogador.informa_propria_jogada, JogadorProxy.timeout_notificacao_jogada, tabuleiro_antes, jogada, tabuleiro_depois)

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois):
        return self._exec_thread(self._jogador.informa_jogada_oponente, JogadorProxy.timeout_notificacao_jogada, tabuleiro_antes, jogada, tabuleiro_depois)

    def informa_fim(self, jogo_final):
        return self._exec_thread(self._jogador.informa_fim, JogadorProxy.timeout_notificacao_fim, jogo_final)


# ==============================================================================
# CLASSE JOGADOR ALEATÓRIO
# ==============================================================================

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

    @classmethod
    def cria_jogador(cls):
        return JogadorAleatorio()


# ==============================================================================
# FUNÇÃO QUE REALIZA AS PARTIDAS (compara_ais)
# ==============================================================================

def compara_ais(primeiro_modulo, segundo_modulo, partidas, progresso_func=None, erro_func=None,
                nome_1=None, nome_2=None, arquivo=None, base_nn=0, retornar_detalhes=False):
    """Executa uma série de partidas entre dois jogadores de IA."""

    if not isinstance(partidas, (int, np.integer)) or partidas <= 0 or partidas % 2 != 0:
        raise ValueError("O número de partidas deve ser um inteiro positivo e par.")

    # Estatísticas do confronto
    vitorias = [0, 0]
    total_pecas = [0, 0]
    saldo_pecas = [0, 0]
    derrotas_tecnicas = [0, 0]
    empates = 0
    partidas_contabilizadas = 0

    # Retorno: resultado simples ou estatísticas completas
    def saida(resultado, status="concluido"):
        if not retornar_detalhes:
            return resultado

        return {
            "resultado": resultado,
            "vitorias": vitorias.copy(),
            "empates": empates,
            "total_pecas": total_pecas.copy(),
            "saldo_pecas": saldo_pecas.copy(),
            "derrotas_tecnicas": derrotas_tecnicas.copy(),
            "partidas_contabilizadas": partidas_contabilizadas,
            "status": status,
        }

    # Criação dos jogadores
    try:
        jogador1 = JogadorProxy(primeiro_modulo)
    except ErroJogador:
        if erro_func:
            erro_func("Impossível criar jogador 1", 0)
        return saida(-1, "falha_criacao")

    try:
        jogador2 = JogadorProxy(segundo_modulo)
    except ErroJogador:
        if erro_func:
            erro_func("Impossível criar jogador 2", 1)
        return saida(1, "falha_criacao")

    jogadores = [jogador1, jogador2]
    nomes = [
        nome_1 or getattr(primeiro_modulo, "__name__", "Jogador 1"),
        nome_2 or getattr(segundo_modulo, "__name__", "Jogador 2"),
    ]

    # Ordem aleatória, garantindo metade das partidas com cada cor
    sequencia_partidas = np.random.default_rng().permutation(partidas)

    # Abre arquivo de registro, se solicitado
    with (open(arquivo, "a", encoding="utf-8") if arquivo else nullcontext()) as f_handle:

        # Registra derrota técnica
        def derrota_tecnica(indice, motivo, registro="abandonou"):
            derrotas_tecnicas[indice] += 1
            vitorias[1 - indice] += 1

            # Resultado convencional: 0 a 64 peças
            total_pecas[1 - indice] += 64
            saldo_pecas[indice] -= 64
            saldo_pecas[1 - indice] += 64

            if erro_func:
                erro_func(motivo, indice)

            if f_handle is not None:
                f_handle.write(f"{registro}\n\n")

        # Executa as partidas
        for j, i in enumerate(sequencia_partidas):
            jogo = Othello()

            # Define quem joga com pretas (+1) e brancas (-1)
            indice_preto = int(i % 2)
            indice_branco = 1 - indice_preto

            preto = jogadores[indice_preto]
            branco = jogadores[indice_branco]

            try:
                # Registra início da partida
                if f_handle is not None:
                    f_handle.write(f"partida_{j + base_nn}\n")
                    f_handle.write(f"{nomes[indice_preto]}\n")
                    f_handle.write(f"{nomes[indice_branco]}\n")

                # Inicialização dos agentes
                try:
                    preto.nova_partida(jogo, 1, nomes[indice_branco])
                except ErroJogador:
                    derrota_tecnica(indice_preto, "Falha ao iniciar partida (pretas)")
                    continue

                try:
                    branco.nova_partida(jogo, -1, nomes[indice_preto])
                except ErroJogador:
                    derrota_tecnica(indice_branco, "Falha ao iniciar partida (brancas)")
                    continue

                interrompida = False

                # Execução das jogadas
                while not jogo.terminou():
                    cor = jogo.jogador_atual()

                    indice_atual = indice_preto if cor == 1 else indice_branco
                    indice_oponente = 1 - indice_atual

                    atual = jogadores[indice_atual]
                    oponente = jogadores[indice_oponente]

                    # Solicita a próxima jogada
                    try:
                        jogada = atual.escolhe_jogada(jogo)
                    except ErroJogador:
                        derrota_tecnica(indice_atual, "Falha ou timeout ao escolher jogada")
                        interrompida = True
                        break

                    # Valida e executa a jogada
                    try:
                        if jogada not in jogo.jogadas_legais():
                            raise ValueError("Jogada inválida")

                        jogo_depois = jogo.joga(jogada)
                    except Exception:
                        derrota_tecnica(indice_atual, "Jogada inválida ou falha ao executar jogada")
                        interrompida = True
                        break

                    if f_handle is not None:
                        f_handle.write(f"{jogada}\n")

                    # Notifica o próprio agente
                    try:
                        atual.informa_propria_jogada(jogo, jogada, jogo_depois)
                    except ErroJogador:
                        derrota_tecnica(indice_atual, "Falha ao notificar própria jogada")
                        interrompida = True
                        break

                    # Notifica o adversário
                    try:
                        oponente.informa_jogada_oponente(jogo, jogada, jogo_depois)
                    except ErroJogador:
                        derrota_tecnica(indice_oponente, "Falha ao notificar jogada adversária")
                        interrompida = True
                        break

                    jogo = jogo_depois

                if interrompida:
                    continue

                # Notifica o fim da partida
                try:
                    preto.informa_fim(jogo)
                except ErroJogador:
                    derrota_tecnica(indice_preto, "Falha ao notificar fim (pretas)", "erro no final")
                    continue

                try:
                    branco.informa_fim(jogo)
                except ErroJogador:
                    derrota_tecnica(indice_branco, "Falha ao notificar fim (brancas)", "erro no final")
                    continue

                # Placar final da partida
                pecas_pretas = jogo.placar(1)
                pecas_brancas = jogo.placar(-1)

                # Soma as peças de cada equipe
                total_pecas[indice_preto] += pecas_pretas
                total_pecas[indice_branco] += pecas_brancas

                # Calcula o saldo de peças
                diferenca = pecas_pretas - pecas_brancas

                saldo_pecas[indice_preto] += diferenca
                saldo_pecas[indice_branco] -= diferenca

                # Contabiliza vitória ou empate
                if diferenca > 0:
                    vitorias[indice_preto] += 1
                elif diferenca < 0:
                    vitorias[indice_branco] += 1
                else:
                    empates += 1

                # Registro do resultado
                if f_handle is not None:
                    f_handle.write(f"pontuação do primeiro jogador: {pecas_pretas}\n\n")

            finally:
                partidas_contabilizadas = j + 1

                if progresso_func:
                    progresso_func(partidas_contabilizadas, vitorias.copy())

    # Resultado final do confronto
    if vitorias[0] > vitorias[1]:
        resultado = 1
    elif vitorias[1] > vitorias[0]:
        resultado = -1
    else:
        resultado = 0

    return saida(resultado)
