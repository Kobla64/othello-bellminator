"""Módulo do bot AlphaZero (Rede Dual Política + Valor + MCTS PUCT com Bitboards) para Othello.

Arquitetura:
- Rede neural dual em NumPy puro (tronco compartilhado 196 -> 160 -> 128):
    * Cabeça de Política P(a|s): distribuição softmax sobre as 64 casas (mascarada por jogadas legais)
    * Cabeça de Valor V(s): estimativa de vitória em [-1, +1] via tanh
- Busca MCTS com fórmula PUCT em Bitboards de 64 bits e reaproveitamento da árvore entre jogadas
- Solucionador exato de fim de jogo (<= 10 casas vazias) para precisão absoluta no final
- Compatível com treinamento em larga escala em GPU/TPU no Google Colab (bots/pesos_alphazero.npz)
"""

import math
import os
import time
import numpy as np

from Bellminator.motor_bitboard import (
    BIT_PARA_COORD,
    BIT_PARA_INDICE,
    COORD_PARA_BIT,
    aplicar_jogada,
    jogo_para_bitboards,
    movimentos_legais,
    resolver_fim_de_jogo,
)
from bots.bot_dqn import DIM_ENTRADA, extrair_vetor_estado

_DIR_BOTS = os.path.dirname(os.path.abspath(__file__))
CAMINHO_PESOS_AZ = os.path.join(_DIR_BOTS, "pesos_alphazero.npz")

# Dimensões da rede AlphaZero
DIM_TRONCO_1 = 160
DIM_TRONCO_2 = 128
DIM_VAL_OCULTA = 32


class RedeAlphaZeroNumPy:
    """Rede neural dual (Política + Valor) em NumPy puro com inferência sub-milissegundo."""

    def __init__(self, semente: int = 123) -> None:
        rng = np.random.default_rng(semente)
        # Tronco compartilhado
        self.w1 = (rng.standard_normal((DIM_ENTRADA, DIM_TRONCO_1)) * np.sqrt(2.0 / DIM_ENTRADA)).astype(np.float32)
        self.b1 = np.zeros(DIM_TRONCO_1, dtype=np.float32)
        self.w2 = (rng.standard_normal((DIM_TRONCO_1, DIM_TRONCO_2)) * np.sqrt(2.0 / DIM_TRONCO_1)).astype(np.float32)
        self.b2 = np.zeros(DIM_TRONCO_2, dtype=np.float32)

        # Cabeça de política (64 casas)
        self.wp = (rng.standard_normal((DIM_TRONCO_2, 64)) * np.sqrt(1.0 / DIM_TRONCO_2)).astype(np.float32)
        self.bp = np.zeros(64, dtype=np.float32)

        # Cabeça de valor (escalar tanh)
        self.wv1 = (rng.standard_normal((DIM_TRONCO_2, DIM_VAL_OCULTA)) * np.sqrt(2.0 / DIM_TRONCO_2)).astype(np.float32)
        self.bv1 = np.zeros(DIM_VAL_OCULTA, dtype=np.float32)
        self.wv2 = (rng.standard_normal((DIM_VAL_OCULTA, 1)) * np.sqrt(1.0 / DIM_VAL_OCULTA)).astype(np.float32)
        self.bv2 = np.zeros(1, dtype=np.float32)

    def avaliar(self, meu: int, opo: int, moves: int) -> tuple[dict[int, float], float]:
        """Retorna (priors_por_bit, valor_v) para o estado (meu, opo)."""
        x = extrair_vetor_estado(meu, opo)
        h1 = np.maximum(0.0, x @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)

        # Política mascarada sobre jogadas legais
        logits = h2 @ self.wp + self.bp
        bits: list[int] = []
        vals_logits: list[float] = []
        m = moves
        while m:
            lsb = m & -m
            m ^= lsb
            bits.append(lsb)
            vals_logits.append(float(logits[BIT_PARA_INDICE[lsb]]))

        priors: dict[int, float] = {}
        if bits:
            max_l = max(vals_logits)
            exps = [math.exp(v - max_l) for v in vals_logits]
            soma_e = sum(exps)
            inv_s = 1.0 / soma_e if soma_e > 0.0 else 1.0 / len(bits)
            for b, e in zip(bits, exps):
                priors[b] = e * inv_s

        # Valor em [-1, 1]
        hv = np.maximum(0.0, h2 @ self.wv1 + self.bv1)
        valor = float(np.tanh((hv @ self.wv2 + self.bv2)[0]))
        return priors, valor

    def passo_treino_lote(
        self,
        x_lote: np.ndarray,
        pi_alvos: np.ndarray,
        z_alvos: np.ndarray,
        lr: float = 0.002,
        weight_decay: float = 1e-4,
    ) -> tuple[float, float]:
        """Executa um passo de treino conjunto (entropia cruzada da política + MSE do valor)."""
        n = x_lote.shape[0]
        if n == 0:
            return 0.0, 0.0

        # Forward
        z1 = x_lote @ self.w1 + self.b1
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.maximum(0.0, z2)

        # Política (softmax estável)
        logits = h2 @ self.wp + self.bp
        logits_est = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits_est)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        perda_p = float(-np.mean(np.sum(pi_alvos * np.log(probs + 1e-8), axis=1)))

        # Valor
        zv1 = h2 @ self.wv1 + self.bv1
        hv1 = np.maximum(0.0, zv1)
        zv2 = hv1 @ self.wv2 + self.bv2
        pred_v = np.tanh(zv2)
        z_col = z_alvos.reshape(-1, 1).astype(np.float32)
        erro_v = pred_v - z_col
        perda_v = float(np.mean(erro_v * erro_v))

        # Gradiente da cabeça de política
        dlogits = (probs - pi_alvos) / n
        dwp = h2.T @ dlogits + weight_decay * self.wp
        dbp = np.sum(dlogits, axis=0)
        dh2_p = dlogits @ self.wp.T

        # Gradiente da cabeça de valor
        dzv2 = (2.0 / n) * erro_v * (1.0 - pred_v * pred_v)
        dwv2 = hv1.T @ dzv2 + weight_decay * self.wv2
        dbv2 = np.sum(dzv2, axis=0)

        dhv1 = dzv2 @ self.wv2.T
        dzv1 = dhv1 * (zv1 > 0.0)
        dwv1 = h2.T @ dzv1 + weight_decay * self.wv1
        dbv1 = np.sum(dzv1, axis=0)
        dh2_v = dzv1 @ self.wv1.T

        # Gradiente do tronco compartilhado
        dh2 = dh2_p + dh2_v
        dz2 = dh2 * (z2 > 0.0)
        dw2 = h1.T @ dz2 + weight_decay * self.w2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.w2.T
        dz1 = dh1 * (z1 > 0.0)
        dw1 = x_lote.T @ dz1 + weight_decay * self.w1
        db1 = np.sum(dz1, axis=0)

        # Clipping e atualização SGD
        for g in (dw1, db1, dw2, db2, dwp, dbp, dwv1, dbv1, dwv2, dbv2):
            np.clip(g, -1.0, 1.0, out=g)

        self.w1 -= lr * dw1
        self.b1 -= lr * db1
        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.wp -= lr * dwp
        self.bp -= lr * dbp
        self.wv1 -= lr * dwv1
        self.bv1 -= lr * dbv1
        self.wv2 -= lr * dwv2
        self.bv2 -= lr * dbv2

        return perda_p, perda_v

    def salvar(self, caminho: str) -> None:
        np.savez_compressed(
            caminho,
            w1=self.w1.astype(np.float32),
            b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32),
            b2=self.b2.astype(np.float32),
            wp=self.wp.astype(np.float32),
            bp=self.bp.astype(np.float32),
            wv1=self.wv1.astype(np.float32),
            bv1=self.bv1.astype(np.float32),
            wv2=self.wv2.astype(np.float32),
            bv2=self.bv2.astype(np.float32),
        )

    def carregar(self, caminho: str) -> bool:
        if not os.path.exists(caminho):
            return False
        d = np.load(caminho)
        self.w1 = d["w1"].astype(np.float32)
        self.b1 = d["b1"].astype(np.float32)
        self.w2 = d["w2"].astype(np.float32)
        self.b2 = d["b2"].astype(np.float32)
        self.wp = d["wp"].astype(np.float32)
        self.bp = d["bp"].astype(np.float32)
        self.wv1 = d["wv1"].astype(np.float32)
        self.bv1 = d["bv1"].astype(np.float32)
        self.wv2 = d["wv2"].astype(np.float32)
        self.bv2 = d["bv2"].astype(np.float32)
        return True


class _NoMCTS:
    """Nó leve da árvore PUCT MCTS."""

    __slots__ = ("meu", "opo", "prior", "visitas", "soma_valor", "filhos", "expandido", "terminal", "valor_terminal")

    def __init__(self, meu: int, opo: int, prior: float = 0.0) -> None:
        self.meu: int = meu
        self.opo: int = opo
        self.prior: float = prior
        self.visitas: int = 0
        self.soma_valor: float = 0.0
        # Mapeia bit_jogada (ou 0 para passe de vez) -> _NoMCTS filho
        self.filhos: dict[int, _NoMCTS] = {}
        self.expandido: bool = False
        self.terminal: bool = False
        self.valor_terminal: float = 0.0


class JogadorAlphaZero:
    """Bot estilo AlphaZero com MCTS PUCT, reaproveitamento de árvore e fim de jogo exato."""

    TEMPO_LIMITE = 0.088  # 88 ms (margem segura abaixo de 150 ms)
    C_PUCT = 1.45
    VAZIOS_FIM_EXATO = 10

    def __init__(self, caminho_pesos: str | None = None) -> None:
        self.meu_lado: int = 1
        self.rede = RedeAlphaZeroNumPy()
        arq = caminho_pesos if caminho_pesos is not None else CAMINHO_PESOS_AZ
        self.pesos_carregados = self.rede.carregar(arq)

        self._raiz: _NoMCTS | None = None
        self.tt_fim: dict[tuple[int, int], tuple[int, int, int]] = {}

    def nova_partida(self, jogo, jogador: int, id_oponente=None) -> None:
        self.meu_lado = jogador
        self._raiz = None
        self.tt_fim.clear()

    def _expandir(self, no: _NoMCTS) -> float:
        """Expande um nó folha usando a rede dual (Política + Valor) e retorna V(s)."""
        moves = movimentos_legais(no.meu, no.opo)
        if moves == 0:
            # Verifica se o oponente também não tem jogadas (fim de jogo)
            moves_opo = movimentos_legais(no.opo, no.meu)
            if moves_opo == 0:
                no.terminal = True
                no.expandido = True
                diff = no.meu.bit_count() - no.opo.bit_count()
                if diff > 0:
                    no.valor_terminal = 0.8 + 0.2 * (diff / 64.0)
                elif diff < 0:
                    no.valor_terminal = -0.8 + 0.2 * (diff / 64.0)
                else:
                    no.valor_terminal = 0.0
                return no.valor_terminal

            # Passe de vez (ação 0)
            no.filhos[0] = _NoMCTS(no.opo, no.meu, prior=1.0)
            no.expandido = True
            _, val_opo = self.rede.avaliar(no.opo, no.meu, moves_opo)
            return -val_opo

        priors, valor = self.rede.avaliar(no.meu, no.opo, moves)
        for bit_j, p in priors.items():
            nm, no_bb = aplicar_jogada(no.meu, no.opo, bit_j)
            no.filhos[bit_j] = _NoMCTS(no_bb, nm, prior=p)
        no.expandido = True
        return valor

    def _executar_simulacao(self, raiz: _NoMCTS) -> None:
        """Executa uma simulação completa (Seleção PUCT -> Expansão -> Retropropagação)."""
        caminho: list[_NoMCTS] = [raiz]
        no = raiz

        while no.expandido and not no.terminal:
            sqrt_n = math.sqrt(no.visitas + 1)
            melhor_score = -1e9
            melhor_filho: _NoMCTS | None = None
            c_puct = self.C_PUCT

            for filho in no.filhos.values():
                # Valor Q do filho está na perspectiva do oponente -> inverte sinal
                q = (-filho.soma_valor / filho.visitas) if filho.visitas > 0 else 0.0
                u = c_puct * filho.prior * sqrt_n / (1 + filho.visitas)
                score = q + u
                if score > melhor_score:
                    melhor_score = score
                    melhor_filho = filho

            if melhor_filho is None:
                break
            no = melhor_filho
            caminho.append(no)

        if no.terminal:
            valor = no.valor_terminal
        else:
            valor = self._expandir(no)

        # Retropropagação alternando sinal a cada nível
        for nodo in reversed(caminho):
            nodo.visitas += 1
            nodo.soma_valor += valor
            valor = -valor

    def escolhe_jogada(self, jogo) -> tuple[int, int]:
        inicio = time.perf_counter()
        limite = inicio + self.TEMPO_LIMITE

        meu, opo = jogo_para_bitboards(jogo)
        moves = movimentos_legais(meu, opo)

        # Jogada única: resposta instantânea
        if moves & (moves - 1) == 0:
            return BIT_PARA_COORD[moves]

        vazios = 64 - (meu | opo).bit_count()

        # Solucionador exato de fim de jogo (<= 10 casas vazias)
        if vazios <= self.VAZIOS_FIM_EXATO:
            contador = [0]
            _, melhor_exato, timeout_exato = resolver_fim_de_jogo(
                meu, opo, -64, 64, False, limite, time.perf_counter, contador, self.tt_fim
            )
            if not timeout_exato and melhor_exato != 0:
                return BIT_PARA_COORD[melhor_exato]

        # Reaproveita raiz da árvore MCTS se o estado coincidir
        if self._raiz is None or self._raiz.meu != meu or self._raiz.opo != opo:
            self._raiz = _NoMCTS(meu, opo)

        raiz = self._raiz
        if not raiz.expandido:
            self._expandir(raiz)

        # Executa simulações PUCT até o limite estrito de tempo
        while time.perf_counter() < limite:
            self._executar_simulacao(raiz)

        # Escolhe a ação mais visitada (desempate por valor médio Q)
        melhor_bit = moves & -moves
        melhor_chave = (-1, -1e9)
        for bit_j, filho in raiz.filhos.items():
            if bit_j == 0:
                continue
            q = (-filho.soma_valor / filho.visitas) if filho.visitas > 0 else -1.0
            chave = (filho.visitas, q)
            if chave > melhor_chave:
                melhor_chave = chave
                melhor_bit = bit_j

        return BIT_PARA_COORD[melhor_bit]

    def _avancar_raiz(self, jogada: tuple[int, int]) -> None:
        """Avança a raiz MCTS após um lance para reaproveitar simulações anteriores."""
        if self._raiz is None or not self._raiz.expandido:
            return
        bit_j = COORD_PARA_BIT.get(jogada, 0)
        proximo = self._raiz.filhos.get(bit_j)
        if proximo is not None:
            # Se o próximo nó for um passe obrigatório, avança também pelo passe
            if proximo.expandido and len(proximo.filhos) == 1 and 0 in proximo.filhos:
                proximo = proximo.filhos[0]
            self._raiz = proximo
        else:
            self._raiz = None

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        self._avancar_raiz(jogada)

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        self._avancar_raiz(jogada)

    def informa_fim(self, jogo_final) -> None:
        self._raiz = None


def cria_jogador() -> JogadorAlphaZero:
    """Cria e retorna uma nova instância do JogadorAlphaZero."""
    return JogadorAlphaZero()
