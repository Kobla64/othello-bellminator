"""Módulo do bot DQN (Deep Q-Network / Rede de Valor de Pós-Estado) para Othello.

Arquitetura:
- Rede neural profunda em NumPy puro (196 -> 128 -> 64 -> 1 com ativação ReLU e saída tanh)
- Avaliação de pós-estados Q(s, a) = -V(s') acelerada por Bitboards de 64 bits
- Busca Alpha-Beta com aprofundamento iterativo guiada pela rede DQN + solucionador exato de fim de jogo
- Aprendizado online suave em informa_fim() (orçamento de 3000 ms) para adaptação durante confrontos
- Compatível com pesos treinados localmente ou em GPU/TPU no Google Colab (bots/pesos_dqn.npz)
"""

import os
import time
import numpy as np

from Bellminator.motor_bitboard import (
    BIT_PARA_COORD,
    BIT_PARA_INDICE,
    MASCARA_64,
    aplicar_jogada,
    contar_estaveis_bordas,
    contar_fronteira,
    jogo_para_bitboards,
    movimentos_legais,
    resolver_fim_de_jogo,
)

_DIR_BOTS = os.path.dirname(os.path.abspath(__file__))
CAMINHO_PESOS_DQN = os.path.join(_DIR_BOTS, "pesos_dqn.npz")

# Dimensões da arquitetura DQN
DIM_ENTRADA = 196
DIM_OCULTA_1 = 128
DIM_OCULTA_2 = 64

# Máscaras para extração vetorizada rápida de 64 bits -> vetor float32
_DESLOCAMENTOS = np.arange(64, dtype=np.uint64)


def extrair_vetor_estado(meu: int, opo: int) -> np.ndarray:
    """Converte bitboards (meu, opo) em vetor de características (196,) float32."""
    moves_m = movimentos_legais(meu, opo)
    moves_o = movimentos_legais(opo, meu)

    x = np.zeros(DIM_ENTRADA, dtype=np.float32)

    # Plano 0 (0..63): minhas peças
    m = meu
    while m:
        lsb = m & -m
        x[BIT_PARA_INDICE[lsb]] = 1.0
        m ^= lsb

    # Plano 1 (64..127): peças do oponente
    o = opo
    while o:
        lsb = o & -o
        x[64 + BIT_PARA_INDICE[lsb]] = 1.0
        o ^= lsb

    # Plano 2 (128..191): jogadas legais disponíveis para mim
    mv = moves_m
    while mv:
        lsb = mv & -mv
        x[128 + BIT_PARA_INDICE[lsb]] = 1.0
        mv ^= lsb

    # Características globais (192..195)
    total = (meu | opo).bit_count()
    mob_m = moves_m.bit_count()
    mob_o = moves_o.bit_count()
    est_m = contar_estaveis_bordas(meu)
    est_o = contar_estaveis_bordas(opo)
    vaz = ~(meu | opo) & MASCARA_64
    fr_m = contar_fronteira(meu, vaz)
    fr_o = contar_fronteira(opo, vaz)

    x[192] = total / 64.0
    x[193] = (mob_m - mob_o) / (mob_m + mob_o + 2.0)
    x[194] = (est_m - est_o) / 16.0
    x[195] = (fr_o - fr_m) / (fr_m + fr_o + 2.0)
    return x


class RedeDQNNumPy:
    """Rede neural densa em NumPy puro para inferência rápida e backpropagation leve."""

    def __init__(self, semente: int = 42) -> None:
        rng = np.random.default_rng(semente)
        # Inicialização He (Kaiming) para camadas ReLU
        self.w1 = (rng.standard_normal((DIM_ENTRADA, DIM_OCULTA_1)) * np.sqrt(2.0 / DIM_ENTRADA)).astype(np.float32)
        self.b1 = np.zeros(DIM_OCULTA_1, dtype=np.float32)
        self.w2 = (rng.standard_normal((DIM_OCULTA_1, DIM_OCULTA_2)) * np.sqrt(2.0 / DIM_OCULTA_1)).astype(np.float32)
        self.b2 = np.zeros(DIM_OCULTA_2, dtype=np.float32)
        self.w3 = (rng.standard_normal((DIM_OCULTA_2, 1)) * np.sqrt(1.0 / DIM_OCULTA_2)).astype(np.float32)
        self.b3 = np.zeros(1, dtype=np.float32)

    def forward_lote(self, x: np.ndarray) -> np.ndarray:
        """Executa forward em lote (N, 196) -> valores (N,) em [-1, 1]."""
        h1 = np.maximum(0.0, x @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        out = np.tanh(h2 @ self.w3 + self.b3)
        return out.reshape(-1)

    def avaliar_unico(self, meu: int, opo: int) -> float:
        """Avalia uma única posição (meu, opo) em [-1.0, 1.0]."""
        x = extrair_vetor_estado(meu, opo)
        h1 = np.maximum(0.0, x @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        return float(np.tanh((h2 @ self.w3 + self.b3)[0]))

    def passo_treino_lote(
        self,
        x_lote: np.ndarray,
        alvos: np.ndarray,
        lr: float = 0.001,
        weight_decay: float = 1e-4,
    ) -> float:
        """Executa um passo de descida do gradiente (MSE) em lote e retorna a perda média."""
        n = x_lote.shape[0]
        if n == 0:
            return 0.0

        z1 = x_lote @ self.w1 + self.b1
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.maximum(0.0, z2)
        z3 = h2 @ self.w3 + self.b3
        pred = np.tanh(z3)

        alvos_col = alvos.reshape(-1, 1).astype(np.float32)
        erro = pred - alvos_col
        perda = float(np.mean(erro * erro))

        # Backpropagation vetorizado
        dz3 = (2.0 / n) * erro * (1.0 - pred * pred)
        dw3 = h2.T @ dz3 + weight_decay * self.w3
        db3 = np.sum(dz3, axis=0)

        dh2 = dz3 @ self.w3.T
        dz2 = dh2 * (z2 > 0.0)
        dw2 = h1.T @ dz2 + weight_decay * self.w2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.w2.T
        dz1 = dh1 * (z1 > 0.0)
        dw1 = x_lote.T @ dz1 + weight_decay * self.w1
        db1 = np.sum(dz1, axis=0)

        # Clipping de gradiente para estabilidade numérica
        for g in (dw1, db1, dw2, db2, dw3, db3):
            np.clip(g, -1.0, 1.0, out=g)

        self.w3 -= lr * dw3
        self.b3 -= lr * db3
        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.w1 -= lr * dw1
        self.b1 -= lr * db1
        return perda

    def salvar(self, caminho: str) -> None:
        np.savez_compressed(
            caminho,
            w1=self.w1.astype(np.float32),
            b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32),
            b2=self.b2.astype(np.float32),
            w3=self.w3.astype(np.float32),
            b3=self.b3.astype(np.float32),
        )

    def carregar(self, caminho: str) -> bool:
        if not os.path.exists(caminho):
            return False
        d = np.load(caminho)
        self.w1 = d["w1"].astype(np.float32)
        self.b1 = d["b1"].astype(np.float32)
        self.w2 = d["w2"].astype(np.float32)
        self.b2 = d["b2"].astype(np.float32)
        self.w3 = d["w3"].astype(np.float32)
        self.b3 = d["b3"].astype(np.float32)
        return True


class JogadorDQN:
    """Agente Deep Q-Network com busca Alpha-Beta rasa e aprendizado online em informa_fim()."""

    TEMPO_LIMITE = 0.078  # 78 ms (margem ampla abaixo de 150 ms)
    VAZIOS_FIM_EXATO = 10

    def __init__(self, caminho_pesos: str | None = None, aprendizado_online: bool = True) -> None:
        self.meu_lado: int = 1
        self.rede = RedeDQNNumPy()
        arq = caminho_pesos if caminho_pesos is not None else CAMINHO_PESOS_DQN
        self.pesos_carregados = self.rede.carregar(arq)
        self.aprendizado_online = aprendizado_online

        self.tt_fim: dict[tuple[int, int], tuple[int, int, int]] = {}
        self._limite_tempo: float = 0.0
        self._nos: int = 0
        self._timeout: bool = False
        self._estados_partida: list[tuple[np.ndarray, int]] = []

    def nova_partida(self, jogo, jogador: int, id_oponente=None) -> None:
        self.meu_lado = jogador
        self.tt_fim.clear()
        self._estados_partida = []

    def _avaliar_filhos_em_lote(self, meu: int, opo: int, moves: int) -> list[tuple[float, int, int, int]]:
        """Avalia todos os pós-estados filhos em uma única chamada vetorizada da rede DQN."""
        bits: list[int] = []
        proximos: list[tuple[int, int]] = []
        vetores: list[np.ndarray] = []

        m = moves
        while m:
            lsb = m & -m
            m ^= lsb
            nm, no = aplicar_jogada(meu, opo, lsb)
            bits.append(lsb)
            proximos.append((nm, no))
            # Perspectiva do oponente no pós-estado (no, nm)
            vetores.append(extrair_vetor_estado(no, nm))

        matriz = np.stack(vetores, axis=0)
        vals_opo = self.rede.forward_lote(matriz)

        # Q(s, a) = -V(s'_oponente)
        resultado: list[tuple[float, int, int, int]] = []
        for idx, lsb in enumerate(bits):
            nm, no = proximos[idx]
            resultado.append((float(-vals_opo[idx]), lsb, nm, no))
        resultado.sort(key=lambda item: item[0], reverse=True)
        return resultado

    def _negamax_dqn(
        self,
        meu: int,
        opo: int,
        profundidade: int,
        alpha: float,
        beta: float,
        passou: bool,
    ) -> float:
        self._nos += 1
        if (self._nos & 7) == 0 and time.perf_counter() >= self._limite_tempo:
            self._timeout = True
            return 0.0

        moves = movimentos_legais(meu, opo)
        if moves == 0:
            if passou:
                diff = meu.bit_count() - opo.bit_count()
                if diff > 0:
                    return 2.0 + diff / 64.0
                if diff < 0:
                    return -2.0 + diff / 64.0
                return 0.0
            return -self._negamax_dqn(opo, meu, profundidade, -beta, -alpha, True)

        if profundidade == 1:
            # Avalia todos os filhos em lote e retorna o maior valor Q(s, a)
            filhos = self._avaliar_filhos_em_lote(meu, opo, moves)
            return filhos[0][0]

        filhos = self._avaliar_filhos_em_lote(meu, opo, moves)
        melhor = -1e9
        for _, _, nm, no in filhos:
            val = -self._negamax_dqn(no, nm, profundidade - 1, -beta, -alpha, False)
            if self._timeout:
                return 0.0
            if val > melhor:
                melhor = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return melhor

    def escolhe_jogada(self, jogo) -> tuple[int, int]:
        inicio = time.perf_counter()
        self._limite_tempo = inicio + self.TEMPO_LIMITE
        self._nos = 0
        self._timeout = False

        meu, opo = jogo_para_bitboards(jogo)
        moves = movimentos_legais(meu, opo)

        # Registra estado para atualização online ao fim da partida
        if self.aprendizado_online:
            self._estados_partida.append((extrair_vetor_estado(meu, opo), self.meu_lado))

        if moves & (moves - 1) == 0:
            return BIT_PARA_COORD[moves]

        vazios = 64 - (meu | opo).bit_count()

        # Solucionador exato de fim de jogo (<= 10 vazios)
        if vazios <= self.VAZIOS_FIM_EXATO:
            contador = [0]
            _, melhor_exato, timeout_exato = resolver_fim_de_jogo(
                meu, opo, -64, 64, False, self._limite_tempo, time.perf_counter, contador, self.tt_fim
            )
            if not timeout_exato and melhor_exato != 0:
                return BIT_PARA_COORD[melhor_exato]

        # Profundidade 1 instantânea via avaliação em lote (garante resposta imediata)
        filhos_raiz = self._avaliar_filhos_em_lote(meu, opo, moves)
        melhor_bit = filhos_raiz[0][1]

        # Aprofundamento iterativo (profundidade 2, 3, 4...) enquanto houver tempo
        for prof in range(2, min(vazios, 6) + 1):
            if time.perf_counter() >= self._limite_tempo:
                break
            alpha = -1e9
            beta = 1e9
            melhor_prof_val = -1e9
            melhor_prof_bit = filhos_raiz[0][1]
            completa = True

            for _, lsb, nm, no in filhos_raiz:
                val = -self._negamax_dqn(no, nm, prof - 1, -beta, -alpha, False)
                if self._timeout:
                    completa = False
                    break
                if val > melhor_prof_val:
                    melhor_prof_val = val
                    melhor_prof_bit = lsb
                if val > alpha:
                    alpha = val

            if completa:
                melhor_bit = melhor_prof_bit
            else:
                break

        return BIT_PARA_COORD[melhor_bit]

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_fim(self, jogo_final) -> None:
        """Executa atualização TD online leve nos estados visitados da partida (limite: 3000 ms)."""
        if not self.aprendizado_online or not self._estados_partida:
            return
        try:
            minhas_pecas = jogo_final.placar(self.meu_lado)
            pecas_opo = jogo_final.placar(-self.meu_lado)
            diff = minhas_pecas - pecas_opo
            if diff > 0:
                z = 0.75 + 0.25 * (diff / 64.0)
            elif diff < 0:
                z = -0.75 + 0.25 * (diff / 64.0)
            else:
                z = 0.0

            x_lote = np.stack([item[0] for item in self._estados_partida], axis=0)
            # Desconto leve por passo para priorizar estados mais próximos do desfecho
            n = len(self._estados_partida)
            alvos = np.array([z * (0.98 ** (n - 1 - i)) for i in range(n)], dtype=np.float32)
            # Taxa de aprendizado conservadora para adaptação suave sem esquecimento catastrófico
            self.rede.passo_treino_lote(x_lote, alvos, lr=0.0005, weight_decay=1e-4)
        except Exception:
            pass


def cria_jogador() -> JogadorDQN:
    """Cria e retorna uma nova instância do JogadorDQN."""
    return JogadorDQN()
