"""Adaptação fiel do bot Policy Gradient (REINFORCE Conv2D) do branch `yuuki-notebook`.

Mantém exatamente a arquitetura original de `Othello.ipynb` (`RedePoliticaConv2D`:
Conv2d(3 -> 10, kernel 3x3, padding 1) -> ReLU -> Flatten(640) -> Linear(640 -> 64)
+ softmax mascarado), implementada em NumPy puro para rodar sem exigir PyTorch
localmente (e também aceita `id_oponente=None` para compatibilidade com `compara_ais`).
"""

import os
import warnings
import numpy as np

_DIR_BOTS = os.path.dirname(os.path.abspath(__file__))
CAMINHO_PESOS_YUUKI = os.path.join(_DIR_BOTS, "pesos_yuuki_pg.npz")


def converter_para_3_canais(jogo, cor: int) -> np.ndarray:
    """Converte o tabuleiro 8x8 para 3 canais (próprio, oponente, jogadas legais)."""
    estado = jogo.tabuleiro()
    canal_proprio = (estado == cor).astype(np.float32)
    canal_oponente = (estado == -cor).astype(np.float32)
    canal_jogadas = np.zeros((8, 8), dtype=np.float32)
    for linha, col in jogo.jogadas_legais():
        canal_jogadas[linha, col] = 1.0
    return np.stack([canal_proprio, canal_oponente, canal_jogadas], axis=0)


def _im2col_3x3(x_3x8x8: np.ndarray) -> np.ndarray:
    """Extrai os 64 patches 3x3 com padding=1 -> matriz (64, 27)."""
    pad = np.pad(x_3x8x8, ((0, 0), (1, 1), (1, 1)), mode="constant")
    patches = np.empty((64, 27), dtype=np.float32)
    idx = 0
    for r in range(8):
        for c in range(8):
            patches[idx] = pad[:, r : r + 3, c : c + 3].reshape(-1)
            idx += 1
    return patches


class RedePoliticaConv2DNumPy:
    """Implementação exata em NumPy de `RedePoliticaConv2D(canais=10)` do notebook."""

    def __init__(self, canais: int = 10, semente: int = 7) -> None:
        self.canais = canais
        rng = np.random.default_rng(semente)
        # Conv2d(3, 10, 3x3) representada como matriz (27, 10) + viés (10,)
        self.w_conv = (rng.standard_normal((27, canais)) * np.sqrt(2.0 / 27.0)).astype(np.float32)
        self.b_conv = np.zeros(canais, dtype=np.float32)
        # Linear(canais * 64, 64)
        self.w_fc = (rng.standard_normal((canais * 64, 64)) * np.sqrt(1.0 / (canais * 64))).astype(np.float32)
        self.b_fc = np.zeros(64, dtype=np.float32)

    def forward(self, canais_3x8x8: np.ndarray) -> np.ndarray:
        """Retorna logits (64,) para um único tabuleiro (3, 8, 8)."""
        cols = _im2col_3x3(canais_3x8x8)                 # (64, 27)
        conv_out = np.maximum(0.0, cols @ self.w_conv + self.b_conv)  # (64, 10)
        # Mesmo layout NCHW -> Flatten do PyTorch: (canais, 8, 8) -> (canais * 64,)
        flat = conv_out.T.reshape(-1)
        return flat @ self.w_fc + self.b_fc

    def passo_reinforce(
        self,
        estados: list[np.ndarray],
        acoes: list[int],
        retornos: np.ndarray,
        lr: float = 1e-3,
    ) -> None:
        """Executa um passo REINFORCE (Policy Gradient) igual ao `AgenteOthelloPG_aprendiz`."""
        gw_conv = np.zeros_like(self.w_conv)
        gb_conv = np.zeros_like(self.b_conv)
        gw_fc = np.zeros_like(self.w_fc)
        gb_fc = np.zeros_like(self.b_fc)

        for x, acao, ret in zip(estados, acoes, retornos):
            cols = _im2col_3x3(x)
            z_conv = cols @ self.w_conv + self.b_conv
            h_conv = np.maximum(0.0, z_conv)
            flat = h_conv.T.reshape(-1)
            logits = flat @ self.w_fc + self.b_fc

            validas = x[2].reshape(64) > 0.0
            masked = np.where(validas, logits, -1e9)
            m_max = np.max(masked)
            exps = np.where(validas, np.exp(masked - m_max), 0.0)
            probs = exps / (np.sum(exps) + 1e-12)

            # Gradiente de -log(pi(a|s)) * G em relação aos logits
            dlogits = probs.copy()
            dlogits[acao] -= 1.0
            dlogits *= float(ret)

            gw_fc += np.outer(flat, dlogits)
            gb_fc += dlogits

            dflat = self.w_fc @ dlogits
            dh_conv = dflat.reshape(self.canais, 64).T
            dz_conv = dh_conv * (z_conv > 0.0)

            gw_conv += cols.T @ dz_conv
            gb_conv += np.sum(dz_conv, axis=0)

        for g in (gw_conv, gb_conv, gw_fc, gb_fc):
            np.clip(g, -2.0, 2.0, out=g)

        self.w_conv -= lr * gw_conv
        self.b_conv -= lr * gb_conv
        self.w_fc -= lr * gw_fc
        self.b_fc -= lr * gb_fc

    def salvar(self, caminho: str) -> None:
        np.savez_compressed(
            caminho,
            w_conv=self.w_conv,
            b_conv=self.b_conv,
            w_fc=self.w_fc,
            b_fc=self.b_fc,
        )

    def carregar(self, caminho: str) -> bool:
        if not os.path.exists(caminho):
            return False
        d = np.load(caminho)
        self.w_conv = d["w_conv"].astype(np.float32)
        self.b_conv = d["b_conv"].astype(np.float32)
        self.w_fc = d["w_fc"].astype(np.float32)
        self.b_fc = d["b_fc"].astype(np.float32)
        return True


class AgenteOthelloPGJogo:
    """Agente Policy Gradient do colega (`yuuki-notebook`), pronto para `compara_ais`."""

    def __init__(self, caminho_pesos: str = CAMINHO_PESOS_YUUKI, estocastico: bool = True) -> None:
        self.estocastico = estocastico
        self.modelo = RedePoliticaConv2DNumPy(canais=10)
        if not self.modelo.carregar(caminho_pesos):
            warnings.warn(f"Pesos não encontrados em {caminho_pesos}; jogando com pesos aleatórios.")
        self.cor: int = 1

    def nova_partida(self, jogo, jogador: int, id_oponente=None) -> None:
        self.cor = jogador

    def escolhe_jogada(self, jogo) -> tuple[int, int]:
        jogadas_validas = jogo.jogadas_legais()
        if not jogadas_validas:
            return (0, 0)

        canais = converter_para_3_canais(jogo, self.cor)
        logits = self.modelo.forward(canais)

        mask = np.zeros(64, dtype=bool)
        for lin, col in jogadas_validas:
            mask[lin * 8 + col] = True

        masked = np.where(mask, logits, -1e9)
        if self.estocastico:
            m_max = np.max(masked)
            exps = np.where(mask, np.exp(masked - m_max), 0.0)
            probs = exps / np.sum(exps)
            idx = int(np.random.choice(64, p=probs))
        else:
            idx = int(np.argmax(masked))

        jogada = (idx // 8, idx % 8)
        if jogada in jogadas_validas:
            return jogada
        return jogadas_validas[0]

    def informa_propria_jogada(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_jogada_oponente(self, tabuleiro_antes, jogada, tabuleiro_depois) -> None:
        pass

    def informa_fim(self, jogo_final) -> None:
        pass


def cria_jogador() -> AgenteOthelloPGJogo:
    """Cria e retorna uma nova instância do bot Policy Gradient (`yuuki-notebook`)."""
    return AgenteOthelloPGJogo()
