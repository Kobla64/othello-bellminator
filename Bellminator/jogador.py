"""Módulo principal da equipe Bellminator (v2) para a competição de Othello (PMR3541).

Arquitetura Bellminator v2:
- Motor Nativo em C (zero dependências externas, ~3,6 milhões de nós/s em Bitboards 64 bits)
  com fallback automático em Python puro para portabilidade total.
- Rede N-Tuple Simétrica de 10 estágios (34 padrões incluindo blocos 2x5 de canto) treinada
  via TD(lambda) com AdaGrad sobre os logs oficiais do torneio e self-play profundo.
- Busca PVS Alpha-Beta com Aprofundamento Iterativo, Tabela de Transposição persistente
  de 16 MB, Killer Moves e Heurística de Histórico.
- Solucionador exato de fim de jogo em C:
  * <= 14 casas vazias: resolução exata da diferença de peças [-64, +64]
  * 15..18 casas vazias: prova WLD (vitória/empate/derrota) + refinamento de saldo
- Livro profundo de aberturas pré-computado (prof. 10-11) + adaptação em tempo real
  por oponente em informa_fim() para confrontos de 100 partidas.
"""

import os
import sys
import time
import numpy as np

try:
    from .motor_bitboard import (
        BIT_PARA_COORD,
        BIT_PARA_INDICE,
        INDICE_PARA_COORD,
        MASCARA_64,
        SIMETRIAS_INDICE,
        SIMETRIAS_INVERSA,
        aplicar_jogada,
        contar_estaveis_bordas,
        contar_fronteira,
        estado_canonico,
        jogo_para_bitboards,
        movimentos_legais,
        resolver_fim_de_jogo,
    )
    from .motor_c_wrapper import (
        MOTOR_NATIVO_OK,
        TIPO_CALLBACK_TEMPO,
        TT_BUSCA_MASK,
        TT_FIM_MASK,
        alocar_tt_busca,
        alocar_tt_fim,
        buscar_melhor_jogada_nativo,
        resolver_fim_nativo,
    )
    from .rede_ntuple import RedeNTuple
except ImportError:
    _dir_local = os.path.dirname(os.path.abspath(__file__))
    if _dir_local not in sys.path:
        sys.path.insert(0, _dir_local)
    from motor_bitboard import (  # type: ignore[import-not-found]
        BIT_PARA_COORD,
        BIT_PARA_INDICE,
        INDICE_PARA_COORD,
        MASCARA_64,
        SIMETRIAS_INDICE,
        SIMETRIAS_INVERSA,
        aplicar_jogada,
        contar_estaveis_bordas,
        contar_fronteira,
        estado_canonico,
        jogo_para_bitboards,
        movimentos_legais,
        resolver_fim_de_jogo,
    )
    from motor_c_wrapper import (  # type: ignore[import-not-found]
        MOTOR_NATIVO_OK,
        TIPO_CALLBACK_TEMPO,
        TT_BUSCA_MASK,
        TT_FIM_MASK,
        alocar_tt_busca,
        alocar_tt_fim,
        buscar_melhor_jogada_nativo,
        resolver_fim_nativo,
    )
    from rede_ntuple import RedeNTuple  # type: ignore[import-not-found]

_DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
CAMINHO_PESOS_PADRAO = os.path.join(_DIR_ATUAL, "pesos_ntuple.npz")
CAMINHO_LIVRO_PADRAO = os.path.join(_DIR_ATUAL, "livro_aberturas.npz")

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

_GRUPOS_CANTOS = (
    (1 << 0, 1 << 9, (1 << 1) | (1 << 8)),
    (1 << 7, 1 << 14, (1 << 6) | (1 << 15)),
    (1 << 56, 1 << 49, (1 << 48) | (1 << 57)),
    (1 << 63, 1 << 54, (1 << 55) | (1 << 62)),
)


def _avaliacao_fallback(meu: int, opo: int) -> float:
    """Avaliação heurística de segurança usada apenas se não houver pesos carregados."""
    mob_m = movimentos_legais(meu, opo).bit_count()
    mob_o = movimentos_legais(opo, meu).bit_count()
    if mob_m == 0 and mob_o == 0:
        diff = meu.bit_count() - opo.bit_count()
        return (500.0 + diff) if diff > 0 else ((-500.0 + diff) if diff < 0 else 0.0)

    score = 2.0 * (mob_m - mob_o) / (mob_m + mob_o + 2.0)
    for canto, x_sq, c_sq in _GRUPOS_CANTOS:
        if meu & canto:
            score += 2.5
        elif opo & canto:
            score -= 2.5
        else:
            if meu & x_sq:
                score -= 1.2
            elif opo & x_sq:
                score += 1.2
            score -= 0.45 * (meu & c_sq).bit_count()
            score += 0.45 * (opo & c_sq).bit_count()
    est = contar_estaveis_bordas(meu) - contar_estaveis_bordas(opo)
    vaz = ~(meu | opo) & MASCARA_64
    fr = contar_fronteira(opo, vaz) - contar_fronteira(meu, vaz)
    return score + 0.35 * est + 0.08 * fr


class BellminatorPlayer:
    """Agente Bellminator v2: Motor C Nativo + N-Tuple 10 Estágios + Solucionador Exato."""

    # Orçamento de tempo real por jogada (86 ms = 64 ms de margem abaixo do limite de 150 ms)
    TEMPO_LIMITE_JOGADA = 0.086
    VAZIOS_FIM_EXATO = 14
    VAZIOS_FIM_WLD = 18

    def __init__(self, caminho_pesos: str | None = None, caminho_livro: str | None = None) -> None:
        self.meu_lado: int = 1
        self.id_oponente_atual: str = ""
        self.rede = RedeNTuple()

        arq_pesos = caminho_pesos if caminho_pesos is not None else CAMINHO_PESOS_PADRAO
        self.usando_ntuple: bool = self.rede.carregar(arq_pesos)

        # Carrega livro profundo de aberturas canônicas, se disponível
        self.livro_aberturas: dict[tuple[int, int], tuple[int, int]] = {}
        arq_livro = caminho_livro if caminho_livro is not None else CAMINHO_LIVRO_PADRAO
        if os.path.exists(arq_livro):
            try:
                dl = np.load(arq_livro)
                for mc, oc, b1, b2 in zip(dl["chaves_m"], dl["chaves_o"], dl["best1"], dl["best2"]):
                    self.livro_aberturas[(int(mc), int(oc))] = (int(b1), int(b2))
            except Exception:
                self.livro_aberturas = {}

        # Buffers nativos de Transposition Table + callback de relógio real para o motor C
        self._motor_c_ativo: bool = MOTOR_NATIVO_OK
        self._tt_busca_c = alocar_tt_busca() if self._motor_c_ativo else None
        self._tt_fim_c = alocar_tt_fim() if self._motor_c_ativo else None
        self._idade_tt: int = 1
        self._usou_tt_fim: bool = False
        self._limite_tempo: float = 0.0
        self._cb_tempo_c = TIPO_CALLBACK_TEMPO(self._checar_tempo_c) if self._motor_c_ativo else None

        # Estruturas de fallback em Python puro (usadas apenas sem motor C)
        self.tt: dict[tuple[int, int], tuple[int, int, float, int]] = {}
        self.tt_fim: dict[tuple[int, int], tuple[int, int, int]] = {}
        self.killers: list[int] = [0] * 32
        self._nos: int = 0
        self._timeout: bool = False

        # Memória adaptativa entre partidas (por oponente)
        self._memoria_aberturas: dict[tuple[str, int, int, int], list[float]] = {}
        self._lances_abertura_partida: list[tuple[int, int, int]] = []

    def _checar_tempo_c(self) -> int:
        """Retorna 1 imediatamente ao motor C quando o tempo limite da jogada expira."""
        return 1 if time.perf_counter() >= self._limite_tempo else 0

    def nova_partida(self, jogo, jogador: int, id_oponente=None) -> None:
        self.meu_lado = jogador
        self.id_oponente_atual = str(id_oponente) if id_oponente is not None else "desconhecido"
        self._idade_tt = (self._idade_tt % 250) + 1
        if self._usou_tt_fim and self._tt_fim_c is not None:
            self._tt_fim_c.fill(0)
            self._usou_tt_fim = False
        self.tt.clear()
        self.tt_fim.clear()
        self.killers = [0] * 32
        self._lances_abertura_partida = []

    def _avaliar_py(self, meu: int, opo: int) -> float:
        if self.usando_ntuple:
            return self.rede.avaliar_bruto(meu, opo)
        return _avaliacao_fallback(meu, opo)

    def _ordenar_jogadas_py(self, moves: int, melhor_tt: int, killer: int) -> list[int]:
        jogadas: list[int] = []
        m = moves
        while m:
            lsb = m & -m
            m ^= lsb
            jogadas.append(lsb)

        def chave_prio(b: int) -> int:
            if b == melhor_tt:
                return 20000
            if b == killer:
                return 10000
            return _PRIO_BIT[b]

        jogadas.sort(key=chave_prio, reverse=True)
        return jogadas

    def _negamax_pvs_py(
        self, meu: int, opo: int, profundidade: int, ply: int, alpha: float, beta: float, passou: bool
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
            return self._avaliar_py(meu, opo), 0

        moves = movimentos_legais(meu, opo)
        if moves == 0:
            if passou:
                diff = meu.bit_count() - opo.bit_count()
                return (500.0 + diff, 0) if diff > 0 else ((-500.0 + diff, 0) if diff < 0 else (0.0, 0))
            val, _ = self._negamax_pvs_py(opo, meu, profundidade, ply + 1, -beta, -alpha, True)
            return -val, 0

        killer = self.killers[ply] if ply < 32 else 0
        jogadas = self._ordenar_jogadas_py(moves, melhor_tt, killer)
        melhor_val = -1e9
        melhor_bit = jogadas[0]

        for idx, lsb in enumerate(jogadas):
            nm, no = aplicar_jogada(meu, opo, lsb)
            if idx == 0:
                val, _ = self._negamax_pvs_py(no, nm, profundidade - 1, ply + 1, -beta, -alpha, False)
                val = -val
            else:
                val, _ = self._negamax_pvs_py(no, nm, profundidade - 1, ply + 1, -alpha - 1e-4, -alpha, False)
                val = -val
                if not self._timeout and alpha < val < beta:
                    val, _ = self._negamax_pvs_py(no, nm, profundidade - 1, ply + 1, -beta, -alpha, False)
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

    def _consultar_livro(self, meu_can: int, opo_can: int, sym: int, moves: int) -> int | None:
        """Retorna índice real (0..63) do livro de aberturas, considerando memória adaptativa."""
        par = self.livro_aberturas.get((meu_can, opo_can))
        if par is None:
            return None
        b1_can, b2_can = par
        b1_real = SIMETRIAS_INVERSA[sym][b1_can]
        if not ((moves >> b1_real) & 1):
            return None

        stat1 = self._memoria_aberturas.get((self.id_oponente_atual, meu_can, opo_can, b1_can))
        if stat1 is None or (stat1[0] / stat1[1]) >= -0.05:
            return b1_real

        # Se a 1ª opção perdeu repetidamente contra este oponente, tenta a 2ª opção do livro
        if b2_can < 64:
            b2_real = SIMETRIAS_INVERSA[sym][b2_can]
            if (moves >> b2_real) & 1:
                stat2 = self._memoria_aberturas.get((self.id_oponente_atual, meu_can, opo_can, b2_can))
                if stat2 is None or (stat2[0] / stat2[1]) >= -0.05:
                    return b2_real

        return None

    def _escolher_em_c(
        self, meu: int, opo: int, moves: int, vazios: int, inicio: float
    ) -> int:
        """Executa decisão usando o motor nativo em C com limite estrito de relógio real."""
        assert self._tt_busca_c is not None and self._tt_fim_c is not None
        self._limite_tempo = inicio + self.TEMPO_LIMITE_JOGADA

        # 1. Fase de fim de jogo exato em C (<= 18 casas vazias)
        if vazios <= self.VAZIOS_FIM_WLD:
            if vazios <= 11:
                self._usou_tt_fim = True
                casa_ex, _, _, abortado = resolver_fim_nativo(
                    meu, opo, -64, 64, 50_000_000, self._tt_fim_c, TT_FIM_MASK, self._cb_tempo_c
                )
                if not abortado and 0 <= casa_ex < 64 and ((moves >> casa_ex) & 1):
                    return casa_ex

            # Garante primeiro uma jogada sólida via PVS prof. 7 (~5 ms) como rede de segurança
            self._idade_tt = (self._idade_tt % 250) + 1
            casa_segura, _, _, _ = buscar_melhor_jogada_nativo(
                meu, opo, min(vazios, 7), 25_000,
                self.rede.pesos_planos, self._tt_busca_c, TT_BUSCA_MASK, self._idade_tt, self._cb_tempo_c
            )

            if time.perf_counter() < self._limite_tempo:
                self._usou_tt_fim = True
                if vazios <= self.VAZIOS_FIM_EXATO:
                    casa_ex, _, _, abortado = resolver_fim_nativo(
                        meu, opo, -64, 64, 50_000_000, self._tt_fim_c, TT_FIM_MASK, self._cb_tempo_c
                    )
                    if not abortado and 0 <= casa_ex < 64 and ((moves >> casa_ex) & 1):
                        return casa_ex
                else:
                    # 15..18 vazios: prova rápida de vitória/empate/derrota [-1, +1]
                    casa_wld, placar_wld, _, abortado = resolver_fim_nativo(
                        meu, opo, -1, 1, 50_000_000, self._tt_fim_c, TT_FIM_MASK, self._cb_tempo_c
                    )
                    if not abortado and 0 <= casa_wld < 64 and ((moves >> casa_wld) & 1):
                        if placar_wld > 0 and (self._limite_tempo - time.perf_counter()) >= 0.025:
                            casa_ex, _, _, ab2 = resolver_fim_nativo(
                                meu, opo, 1, 64, 50_000_000, self._tt_fim_c, TT_FIM_MASK, self._cb_tempo_c
                            )
                            if not ab2 and 0 <= casa_ex < 64 and ((moves >> casa_ex) & 1):
                                return casa_ex
                        return casa_wld

            if 0 <= casa_segura < 64 and ((moves >> casa_segura) & 1):
                return casa_segura

        # 2. Busca PVS profunda no meio de jogo em C limitada estritamente pelo relógio real
        self._idade_tt = (self._idade_tt % 250) + 1
        casa, _, _, _ = buscar_melhor_jogada_nativo(
            meu, opo, min(vazios, 16), 50_000_000,
            self.rede.pesos_planos, self._tt_busca_c, TT_BUSCA_MASK, self._idade_tt, self._cb_tempo_c
        )

        if 0 <= casa < 64 and ((moves >> casa) & 1):
            return casa
        return (moves & -moves).bit_length() - 1

    def _escolher_em_python(self, meu: int, opo: int, moves: int, vazios: int, inicio: float) -> int:
        """Fallback em Python puro caso o motor C nativo não esteja disponível."""
        self._limite_tempo = inicio + 0.085
        self._nos = 0
        self._timeout = False

        if vazios <= 11:
            contador = [0]
            _, melhor_ex, timeout_ex = resolver_fim_de_jogo(
                meu, opo, -64, 64, False, self._limite_tempo, time.perf_counter, contador, self.tt_fim
            )
            if not timeout_ex and melhor_ex != 0:
                return BIT_PARA_INDICE[melhor_ex]

        melhor_bit = moves & -moves
        jogadas_raiz = self._ordenar_jogadas_py(moves, 0, 0)
        for prof in range(1, min(vazios, 12) + 1):
            if time.perf_counter() >= self._limite_tempo:
                break
            melhor_prof_val = -1e9
            melhor_prof_bit = jogadas_raiz[0]
            alpha, beta, completa = -1e9, 1e9, True
            for idx, lsb in enumerate(jogadas_raiz):
                nm, no = aplicar_jogada(meu, opo, lsb)
                if prof == 1:
                    val = -self._avaliar_py(no, nm)
                elif idx == 0:
                    v, _ = self._negamax_pvs_py(no, nm, prof - 1, 1, -beta, -alpha, False)
                    val = -v
                else:
                    v, _ = self._negamax_pvs_py(no, nm, prof - 1, 1, -alpha - 1e-4, -alpha, False)
                    val = -v
                    if not self._timeout and alpha < val < beta:
                        v, _ = self._negamax_pvs_py(no, nm, prof - 1, 1, -beta, -alpha, False)
                        val = -v
                if self._timeout:
                    completa = False
                    break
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
        return BIT_PARA_INDICE[melhor_bit]

    def escolhe_jogada(self, jogo) -> tuple[int, int]:
        inicio = time.perf_counter()
        meu, opo = jogo_para_bitboards(jogo)
        moves = movimentos_legais(meu, opo)

        # Jogada única: resposta instantânea
        if moves & (moves - 1) == 0:
            idx = (moves & -moves).bit_length() - 1
            return INDICE_PARA_COORD[idx]

        total_pecas = (meu | opo).bit_count()
        vazios = 64 - total_pecas
        meu_can, opo_can, sym = estado_canonico(meu, opo) if total_pecas <= 16 else (0, 0, 0)

        # 1. Consulta livro profundo de aberturas (se ainda dentro das primeiras jogadas)
        casa_escolhida: int | None = None
        if total_pecas <= 16 and self.livro_aberturas:
            casa_escolhida = self._consultar_livro(meu_can, opo_can, sym, moves)

        # 2. Motor C nativo (ou fallback em Python)
        if casa_escolhida is None:
            if self._motor_c_ativo:
                casa_escolhida = self._escolher_em_c(meu, opo, moves, vazios, inicio)
            else:
                casa_escolhida = self._escolher_em_python(meu, opo, moves, vazios, inicio)

        # Registra lance inicial canônico para adaptação entre partidas contra o mesmo oponente
        if total_pecas <= 16:
            idx_can = SIMETRIAS_INDICE[sym][casa_escolhida]
            self._lances_abertura_partida.append((meu_can, opo_can, idx_can))

        coord = INDICE_PARA_COORD[casa_escolhida]
        return (int(coord[0]), int(coord[1]))

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_fim(self, jogo_final) -> None:
        """Atualiza memória de aberturas contra o oponente atual (limite: 3000 ms)."""
        if not self._lances_abertura_partida:
            return
        try:
            minhas_pecas = jogo_final.placar(self.meu_lado)
            pecas_opo = jogo_final.placar(-self.meu_lado)
            diff = minhas_pecas - pecas_opo
            if diff > 0:
                recompensa = 1.0 + 0.25 * (diff / 64.0)
            elif diff < 0:
                recompensa = -1.0 + 0.25 * (diff / 64.0)
            else:
                recompensa = 0.0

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


def cria_jogador() -> BellminatorPlayer:
    """Cria e retorna uma nova instância do jogador Bellminator v2."""
    return BellminatorPlayer()
