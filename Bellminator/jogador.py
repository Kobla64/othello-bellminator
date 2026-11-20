"""Módulo principal da equipe Bellminator para a competição de Othello (PMR3541).

Arquitetura do campeão Bellminator:
- Aprendizado por Reforço: Rede N-Tuple Simétrica multi-estágio treinada via TD(lambda)
- Motor ultra-rápido: Bitboards de 64 bits (Kogge-Stone)
- Busca tática: Iterative Deepening PVS (Principal Variation Search) + Alpha-Beta + Tabela de Transposição
- Fim de jogo perfeito: Solucionador exato de placar nos últimos lances (<= 11 casas vazias)
- Adaptação em confronto (100 partidas): Memória de aberturas por oponente em informa_fim()
"""

import os
import time

from Bellminator.motor_bitboard import (
    BIT_PARA_COORD,
    BIT_PARA_INDICE,
    COORD_PARA_BIT,
    MASCARA_64,
    MASCARA_CANTOS,
    SIMETRIAS_INDICE,
    SIMETRIAS_INVERSA,
    aplicar_jogada,
    contar_estaveis_bordas,
    contar_fronteira,
    estado_canonico,
    jogo_para_bitboards,
    movimentos_legais,
    resolver_fim_de_jogo,
    transformar_bitboard,
)
from Bellminator.rede_ntuple import RedeNTuple

# Caminho padrão dos pesos treinados (dentro do próprio pacote Bellminator/)
_DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
CAMINHO_PESOS_PADRAO = os.path.join(_DIR_ATUAL, "pesos_ntuple.npz")

# Prioridade estática para ordenação de jogadas no Alpha-Beta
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

# Grupos de cantos para fallback heurístico caso o arquivo de pesos não exista
_GRUPOS_CANTOS = (
    (1 << 0, 1 << 9, (1 << 1) | (1 << 8)),
    (1 << 7, 1 << 14, (1 << 6) | (1 << 15)),
    (1 << 56, 1 << 49, (1 << 48) | (1 << 57)),
    (1 << 63, 1 << 54, (1 << 55) | (1 << 62)),
)


def _avaliacao_fallback(meu: int, opo: int) -> float:
    """Avaliação heurística de segurança usada apenas se não houver pesos treinados."""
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
    """Agente Bellminator: Rede N-Tuple TD(lambda) + PVS Alpha-Beta + Fim de Jogo Exato."""

    # Orçamento de tempo estrito (88 ms), garantindo margem de segurança de 62 ms abaixo do limite de 150 ms
    TEMPO_LIMITE_JOGADA = 0.088
    VAZIOS_FIM_EXATO = 11

    def __init__(self, caminho_pesos: str | None = None) -> None:
        self.meu_lado: int = 1
        self.id_oponente_atual: str = ""
        self.rede = RedeNTuple()

        arquivo = caminho_pesos if caminho_pesos is not None else CAMINHO_PESOS_PADRAO
        self.usando_ntuple: bool = self.rede.carregar(arquivo)

        # Tabelas de transposição (limpas a cada partida para manter memória controlada)
        self.tt: dict[tuple[int, int], tuple[int, int, float, int]] = {}
        self.tt_fim: dict[tuple[int, int], tuple[int, int, int]] = {}
        self.killers: list[int] = [0] * 32

        # Controle interno de tempo na busca
        self._limite_tempo: float = 0.0
        self._nos: int = 0
        self._timeout: bool = False

        # Memória adaptativa entre partidas do confronto de 100 jogos (por oponente)
        # Mapeia (id_oponente, meu_can, opo_can, idx_can) -> [soma_recompensa, contagem]
        self._memoria_aberturas: dict[tuple[str, int, int, int], list[float]] = {}
        self._lances_abertura_partida: list[tuple[int, int, int]] = []

    def nova_partida(self, jogo, jogador: int, id_oponente=None) -> None:
        self.meu_lado = jogador
        self.id_oponente_atual = str(id_oponente) if id_oponente is not None else "desconhecido"
        self.tt.clear()
        self.tt_fim.clear()
        self.killers = [0] * 32
        self._lances_abertura_partida = []

    def _avaliar(self, meu: int, opo: int) -> float:
        """Avalia posição terminal ou via Rede N-Tuple treinada por TD(lambda)."""
        if self.usando_ntuple:
            return self.rede.avaliar_bruto(meu, opo)
        return _avaliacao_fallback(meu, opo)

    def _ordenar_jogadas(self, moves: int, melhor_tt: int, killer: int) -> list[int]:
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

    def _negamax_pvs(
        self,
        meu: int,
        opo: int,
        profundidade: int,
        ply: int,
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
            return self._avaliar(meu, opo), 0

        moves = movimentos_legais(meu, opo)
        if moves == 0:
            if passou:
                diff = meu.bit_count() - opo.bit_count()
                if diff > 0:
                    return 500.0 + diff, 0
                if diff < 0:
                    return -500.0 + diff, 0
                return 0.0, 0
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
                # Janela nula (Principal Variation Search)
                val, _ = self._negamax_pvs(no, nm, profundidade - 1, ply + 1, -alpha - 1e-4, -alpha, False)
                val = -val
                if not self._timeout and alpha < val < beta:
                    val, _ = self._negamax_pvs(no, nm, profundidade - 1, ply + 1, -beta, -alpha, False)
                    val = -val

            if self._timeout:
                return 0.0, 0

            if val > melhor_val:
                melhor_val = val
                melhor_bit = lsb
            if val > alpha:
                alpha = val
            if alpha >= beta:
                if ply < 32:
                    self.killers[ply] = lsb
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

    def _bonus_memoria_abertura(self, meu_can: int, opo_can: int, sym: int, lsb: int) -> float:
        """Retorna pequeno ajuste baseado no histórico de vitórias/derrotas contra o oponente atual."""
        idx_can = SIMETRIAS_INDICE[sym][BIT_PARA_INDICE[lsb]]
        stat = self._memoria_aberturas.get((self.id_oponente_atual, meu_can, opo_can, idx_can))
        if stat is None or stat[1] < 1.0:
            return 0.0
        media = stat[0] / stat[1]
        # Ajuste suave: evita repetir linhas perdedoras contra bots determinísticos
        return 0.12 * media

    def escolhe_jogada(self, jogo) -> tuple[int, int]:
        inicio = time.perf_counter()
        self._limite_tempo = inicio + self.TEMPO_LIMITE_JOGADA
        self._nos = 0
        self._timeout = False

        meu, opo = jogo_para_bitboards(jogo)
        moves = movimentos_legais(meu, opo)

        # Se há apenas uma jogada legal, economiza tempo retornando imediatamente
        if moves & (moves - 1) == 0:
            return BIT_PARA_COORD[moves]

        total_pecas = (meu | opo).bit_count()
        vazios = 64 - total_pecas

        # 1. Solucionador exato de fim de jogo (perfeito nos últimos <= 11 lances)
        if vazios <= self.VAZIOS_FIM_EXATO:
            contador = [0]
            # Primeiro tenta janela de vitória rápida, depois resolve saldo exato
            _, melhor_exato, timeout_exato = resolver_fim_de_jogo(
                meu, opo, -64, 64, False, self._limite_tempo, time.perf_counter, contador, self.tt_fim
            )
            if not timeout_exato and melhor_exato != 0:
                return BIT_PARA_COORD[melhor_exato]

        # 2. Abertura adaptativa para os primeiros lances (até 16 peças)
        usar_memoria = total_pecas <= 16 and len(self._memoria_aberturas) > 0
        meu_can, opo_can, sym = estado_canonico(meu, opo) if total_pecas <= 16 else (0, 0, 0)

        # 3. Aprofundamento Iterativo com PVS + Rede N-Tuple TD(lambda)
        melhor_bit = moves & -moves
        jogadas_raiz = self._ordenar_jogadas(moves, 0, 0)

        for prof in range(1, min(vazios, 14) + 1):
            if time.perf_counter() >= self._limite_tempo:
                break

            melhor_prof_val = -1e9
            melhor_prof_bit = jogadas_raiz[0]
            alpha = -1e9
            beta = 1e9
            completa = True

            for idx, lsb in enumerate(jogadas_raiz):
                nm, no = aplicar_jogada(meu, opo, lsb)
                if prof == 1:
                    val = -self._avaliar(no, nm)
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
                    val += self._bonus_memoria_abertura(meu_can, opo_can, sym, lsb)

                if val > melhor_prof_val:
                    melhor_prof_val = val
                    melhor_prof_bit = lsb
                if val > alpha:
                    alpha = val

            if completa:
                melhor_bit = melhor_prof_bit
                # Coloca o melhor lance da profundidade atual primeiro na próxima iteração
                if melhor_bit in jogadas_raiz:
                    jogadas_raiz.remove(melhor_bit)
                    jogadas_raiz.insert(0, melhor_bit)
            else:
                break

        # Registra lance de abertura para adaptação ao final da partida
        if total_pecas <= 16:
            idx_can = SIMETRIAS_INDICE[sym][BIT_PARA_INDICE[melhor_bit]]
            self._lances_abertura_partida.append((meu_can, opo_can, idx_can))

        return BIT_PARA_COORD[melhor_bit]

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_fim(self, jogo_final) -> None:
        """Atualiza estatísticas de abertura contra o oponente atual (limite: 3000 ms)."""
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
            # Garante que informa_fim nunca lance exceção e cause derrota técnica
            pass


def cria_jogador() -> BellminatorPlayer:
    """Cria e retorna uma nova instância do jogador Bellminator."""
    return BellminatorPlayer()
