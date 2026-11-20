"""Script de treinamento local por Aprendizado por Reforço (CPU / NumPy puro).

Treina os três modelos de Aprendizado por Reforço do projeto:
1. Bellminator (Rede N-Tuple Simétrica via TD(lambda) em self-play) -> Bellminator/pesos_ntuple.npz
2. Bot DQN (Rede de Valor de Pós-Estado via replay de experiência)  -> bots/pesos_dqn.npz
3. Bot AlphaZero (Rede Dual Política + Valor via MCTS self-play)    -> bots/pesos_alphazero.npz

Uso:
    python treinar_bots.py                  # Treina todos os modelos
    python treinar_bots.py --alvo ntuple --partidas 4000
    python treinar_bots.py --alvo dqn --partidas 600
    python treinar_bots.py --alvo alphazero --partidas 300
"""

import argparse
import math
import os
import random
import time
import numpy as np

from Bellminator.motor_bitboard import (
    BIT_PARA_INDICE,
    INICIAL_BRANCAS,
    INICIAL_PRETAS,
    aplicar_jogada,
    movimentos_legais,
    transformar_bitboard,
)
from Bellminator.jogador import CAMINHO_PESOS_PADRAO
from Bellminator.rede_ntuple import RedeNTuple
from bots.bot_alphazero_v1 import (
    CAMINHO_PESOS_AZ,
    RedeAlphaZeroNumPy,
    _NoMCTS,
)
from bots.bot_dqn import (
    CAMINHO_PESOS_DQN,
    RedeDQNNumPy,
    extrair_vetor_estado,
)


def _listar_bits(moves: int) -> list[int]:
    bits: list[int] = []
    m = moves
    while m:
        lsb = m & -m
        m ^= lsb
        bits.append(lsb)
    return bits


def _alvo_resultado(diff_pretas: int) -> float:
    """Combina resultado (vitória/derrota) com saldo de peças para maximizar desempate."""
    if diff_pretas > 0:
        return 0.72 + 0.28 * (diff_pretas / 64.0)
    if diff_pretas < 0:
        return -0.72 + 0.28 * (diff_pretas / 64.0)
    return 0.0


# ==============================================================================
# 1. TREINAMENTO TD(lambda) DA REDE N-TUPLE (BELLMINATOR)
# ==============================================================================

def treinar_ntuple(num_partidas: int = 3500, carregar_existente: bool = True) -> None:
    """Treina a Rede N-Tuple do Bellminator via TD(lambda) em self-play."""
    print(f"\n[N-Tuple TD] Iniciando treinamento ({num_partidas} partidas de self-play)...")
    rede = RedeNTuple()
    if carregar_existente and os.path.exists(CAMINHO_PESOS_PADRAO):
        rede.carregar(CAMINHO_PESOS_PADRAO)
        print(f"[N-Tuple TD] Pesos existentes carregados de {CAMINHO_PESOS_PADRAO}")

    inicio = time.perf_counter()
    erros_janela: list[float] = []

    for ep in range(1, num_partidas + 1):
        # Decaimento suave da taxa de aprendizado e da exploração epsilon
        progresso = ep / num_partidas
        lr = 0.08 * (1.0 - 0.85 * progresso) + 0.008
        epsilon = 0.22 * (1.0 - 0.80 * progresso) + 0.04

        meu = INICIAL_PRETAS
        opo = INICIAL_BRANCAS
        cor = 1  # +1 pretas, -1 brancas
        passou = False
        historico: list[tuple[int, int, int]] = []

        # 2 lances iniciais aleatórios em 60% das partidas para máxima diversidade de aberturas
        lances_aleatorios = 2 if random.random() < 0.60 else 0
        passo = 0

        while True:
            moves = movimentos_legais(meu, opo)
            if moves == 0:
                if passou:
                    break
                passou = True
                meu, opo = opo, meu
                cor = -cor
                continue
            passou = False

            historico.append((meu, opo, cor))
            bits = _listar_bits(moves)

            if passo < lances_aleatorios or random.random() < epsilon:
                escolha = random.choice(bits)
            else:
                # Seleção gulosa 1-ply pela Rede N-Tuple (avalia pós-estado na perspectiva do oponente)
                melhor_v = -1e9
                escolha = bits[0]
                for b in bits:
                    nm, no = aplicar_jogada(meu, opo, b)
                    v = -rede.avaliar_bruto(no, nm)
                    if v > melhor_v:
                        melhor_v = v
                        escolha = b

            meu, opo = aplicar_jogada(meu, opo, escolha)
            meu, opo = opo, meu
            cor = -cor
            passo += 1

        # Calcula placar final na perspectiva das pretas (+1)
        pecas_pretas = meu.bit_count() if cor == 1 else opo.bit_count()
        pecas_brancas = opo.bit_count() if cor == 1 else meu.bit_count()
        diff_pretas = pecas_pretas - pecas_brancas

        erro = rede.atualizar_partida_td(historico, diff_pretas, taxa_aprendizado=lr, lambd=0.65)
        erros_janela.append(erro)

        if ep % max(1, num_partidas // 10) == 0 or ep == num_partidas:
            elapsed = time.perf_counter() - inicio
            erro_medio = sum(erros_janela[-200:]) / len(erros_janela[-200:])
            print(
                f"[N-Tuple TD] Partida {ep:5d}/{num_partidas} | "
                f"Erro TD médio: {erro_medio:.4f} | lr={lr:.4f} | eps={epsilon:.3f} | "
                f"Tempo: {elapsed:.1f}s ({ep / elapsed:.1f} partidas/s)"
            )

    rede.salvar(CAMINHO_PESOS_PADRAO)
    tam_kb = os.path.getsize(CAMINHO_PESOS_PADRAO) / 1024.0
    print(f"[N-Tuple TD] Concluído! Pesos salvos em {CAMINHO_PESOS_PADRAO} ({tam_kb:.1f} KB).")


# ==============================================================================
# 2. TREINAMENTO DO BOT DQN (EXPERIENCE REPLAY + SELF-PLAY)
# ==============================================================================

def treinar_dqn(num_partidas: int = 500, carregar_existente: bool = True) -> None:
    """Treina a rede neural DQN por self-play com Experience Replay e aumento de simetrias."""
    print(f"\n[DQN] Iniciando treinamento ({num_partidas} partidas de self-play)...")
    rede = RedeDQNNumPy()
    if carregar_existente and os.path.exists(CAMINHO_PESOS_DQN):
        rede.carregar(CAMINHO_PESOS_DQN)
        print(f"[DQN] Pesos existentes carregados de {CAMINHO_PESOS_DQN}")

    # Buffer circular de experiência (vetores X e alvos Z)
    cap_buffer = 18000
    buf_x = np.zeros((cap_buffer, 196), dtype=np.float32)
    buf_y = np.zeros(cap_buffer, dtype=np.float32)
    buf_tam = 0
    buf_pos = 0

    inicio = time.perf_counter()
    perdas: list[float] = []

    for ep in range(1, num_partidas + 1):
        progresso = ep / num_partidas
        epsilon = 0.30 * (1.0 - 0.80 * progresso) + 0.05
        lr = 0.008 * (1.0 - 0.70 * progresso) + 0.002

        meu = INICIAL_PRETAS
        opo = INICIAL_BRANCAS
        cor = 1
        passou = False
        estados_ep: list[tuple[int, int, int]] = []

        while True:
            moves = movimentos_legais(meu, opo)
            if moves == 0:
                if passou:
                    break
                passou = True
                meu, opo = opo, meu
                cor = -cor
                continue
            passou = False

            estados_ep.append((meu, opo, cor))
            bits = _listar_bits(moves)

            if random.random() < epsilon:
                escolha = random.choice(bits)
            else:
                # Avalia todos os filhos em lote via DQN
                proximos = [aplicar_jogada(meu, opo, b) for b in bits]
                matriz = np.stack([extrair_vetor_estado(no, nm) for nm, no in proximos], axis=0)
                vals = -rede.forward_lote(matriz)
                escolha = bits[int(np.argmax(vals))]

            meu, opo = aplicar_jogada(meu, opo, escolha)
            meu, opo = opo, meu
            cor = -cor

        pecas_pretas = meu.bit_count() if cor == 1 else opo.bit_count()
        pecas_brancas = opo.bit_count() if cor == 1 else meu.bit_count()
        z_pretas = _alvo_resultado(pecas_pretas - pecas_brancas)

        # Insere estados no buffer com 1 simetria aleatória extra para generalização
        n_est = len(estados_ep)
        for idx, (m_bb, o_bb, c_vez) in enumerate(estados_ep):
            desconto = 0.99 ** (n_est - 1 - idx)
            alvo = (z_pretas if c_vez == 1 else -z_pretas) * desconto
            sym = random.randint(0, 7)
            tm = transformar_bitboard(m_bb, sym)
            to = transformar_bitboard(o_bb, sym)
            buf_x[buf_pos] = extrair_vetor_estado(tm, to)
            buf_y[buf_pos] = alvo
            buf_pos = (buf_pos + 1) % cap_buffer
            if buf_tam < cap_buffer:
                buf_tam += 1

        # Passos de treino em mini-lotes sobre o replay buffer
        if buf_tam >= 256:
            for _ in range(4):
                idxs = np.random.randint(0, buf_tam, size=128)
                perda = rede.passo_treino_lote(buf_x[idxs], buf_y[idxs], lr=lr)
                perdas.append(perda)

        if ep % max(1, num_partidas // 5) == 0 or ep == num_partidas:
            elapsed = time.perf_counter() - inicio
            p_med = sum(perdas[-100:]) / max(1, len(perdas[-100:]))
            print(
                f"[DQN] Partida {ep:4d}/{num_partidas} | Perda MSE: {p_med:.4f} | "
                f"Buffer: {buf_tam} | Tempo: {elapsed:.1f}s"
            )

    rede.salvar(CAMINHO_PESOS_DQN)
    tam_kb = os.path.getsize(CAMINHO_PESOS_DQN) / 1024.0
    print(f"[DQN] Concluído! Pesos salvos em {CAMINHO_PESOS_DQN} ({tam_kb:.1f} KB).")


# ==============================================================================
# 3. TREINAMENTO DO BOT ALPHAZERO (SELF-PLAY MCTS PUCT -> POLÍTICA + VALOR)
# ==============================================================================

def _mcts_treino(rede: RedeAlphaZeroNumPy, meu: int, opo: int, num_sims: int) -> tuple[int, np.ndarray]:
    """Executa MCTS PUCT com ruído Dirichlet na raiz e retorna (bit_escolhido, vetor_pi_64)."""
    raiz = _NoMCTS(meu, opo)
    moves = movimentos_legais(meu, opo)
    priors, _ = rede.avaliar(meu, opo, moves)

    # Ruído Dirichlet na raiz para exploração durante self-play
    bits_raiz = list(priors.keys())
    if len(bits_raiz) > 1:
        ruido = np.random.dirichlet([0.3] * len(bits_raiz))
        for b, r in zip(bits_raiz, ruido):
            priors[b] = 0.75 * priors[b] + 0.25 * float(r)

    for b, p in priors.items():
        nm, no = aplicar_jogada(meu, opo, b)
        raiz.filhos[b] = _NoMCTS(no, nm, prior=p)
    raiz.expandido = True

    c_puct = 1.4
    for _ in range(num_sims):
        caminho: list[_NoMCTS] = [raiz]
        no = raiz
        while no.expandido and not no.terminal:
            sqrt_n = math.sqrt(no.visitas + 1)
            melhor_s = -1e9
            melhor_f: _NoMCTS | None = None
            for f in no.filhos.values():
                q = (-f.soma_valor / f.visitas) if f.visitas > 0 else 0.0
                s = q + c_puct * f.prior * sqrt_n / (1 + f.visitas)
                if s > melhor_s:
                    melhor_s = s
                    melhor_f = f
            if melhor_f is None:
                break
            no = melhor_f
            caminho.append(no)

        if no.terminal:
            val = no.valor_terminal
        else:
            mv = movimentos_legais(no.meu, no.opo)
            if mv == 0:
                mv_o = movimentos_legais(no.opo, no.meu)
                if mv_o == 0:
                    no.terminal = True
                    no.expandido = True
                    no.valor_terminal = _alvo_resultado(no.meu.bit_count() - no.opo.bit_count())
                    val = no.valor_terminal
                else:
                    no.filhos[0] = _NoMCTS(no.opo, no.meu, prior=1.0)
                    no.expandido = True
                    _, vo = rede.avaliar(no.opo, no.meu, mv_o)
                    val = -vo
            else:
                pr, val = rede.avaliar(no.meu, no.opo, mv)
                for b, p in pr.items():
                    nm, no_bb = aplicar_jogada(no.meu, no.opo, b)
                    no.filhos[b] = _NoMCTS(no_bb, nm, prior=p)
                no.expandido = True

        for nodo in reversed(caminho):
            nodo.visitas += 1
            nodo.soma_valor += val
            val = -val

    # Constrói distribuição alvo pi (64,) proporcional às visitas
    pi = np.zeros(64, dtype=np.float32)
    visitas_lista = [f.visitas for f in raiz.filhos.values()]
    bits_lista = list(raiz.filhos.keys())
    soma_v = sum(visitas_lista)
    if soma_v > 0:
        for b, v in zip(bits_lista, visitas_lista):
            pi[BIT_PARA_INDICE[b]] = v / soma_v
        probs = np.array(visitas_lista, dtype=np.float64) / soma_v
        escolha = bits_lista[int(np.random.choice(len(bits_lista), p=probs))]
    else:
        escolha = bits_lista[0]
        pi[BIT_PARA_INDICE[escolha]] = 1.0

    return escolha, pi


def treinar_alphazero(num_partidas: int = 120, sims_mcts: int = 24, carregar_existente: bool = True) -> None:
    """Treina a rede AlphaZero (Política + Valor) via self-play MCTS local."""
    print(f"\n[AlphaZero] Iniciando treinamento ({num_partidas} partidas, {sims_mcts} sims MCTS/lance)...")
    rede = RedeAlphaZeroNumPy()
    if carregar_existente and os.path.exists(CAMINHO_PESOS_AZ):
        rede.carregar(CAMINHO_PESOS_AZ)
        print(f"[AlphaZero] Pesos existentes carregados de {CAMINHO_PESOS_AZ}")

    cap = 10000
    buf_x = np.zeros((cap, 196), dtype=np.float32)
    buf_pi = np.zeros((cap, 64), dtype=np.float32)
    buf_z = np.zeros(cap, dtype=np.float32)
    tam = 0
    pos = 0

    inicio = time.perf_counter()
    perdas_p: list[float] = []
    perdas_v: list[float] = []

    for ep in range(1, num_partidas + 1):
        meu = INICIAL_PRETAS
        opo = INICIAL_BRANCAS
        cor = 1
        passou = False
        traj: list[tuple[np.ndarray, np.ndarray, int]] = []

        while True:
            moves = movimentos_legais(meu, opo)
            if moves == 0:
                if passou:
                    break
                passou = True
                meu, opo = opo, meu
                cor = -cor
                continue
            passou = False

            x_est = extrair_vetor_estado(meu, opo)
            escolha, pi = _mcts_treino(rede, meu, opo, sims_mcts)
            traj.append((x_est, pi, cor))

            meu, opo = aplicar_jogada(meu, opo, escolha)
            meu, opo = opo, meu
            cor = -cor

        pecas_pretas = meu.bit_count() if cor == 1 else opo.bit_count()
        pecas_brancas = opo.bit_count() if cor == 1 else meu.bit_count()
        z_pretas = _alvo_resultado(pecas_pretas - pecas_brancas)

        for x_est, pi, c_vez in traj:
            buf_x[pos] = x_est
            buf_pi[pos] = pi
            buf_z[pos] = z_pretas if c_vez == 1 else -z_pretas
            pos = (pos + 1) % cap
            if tam < cap:
                tam += 1

        if tam >= 128:
            for _ in range(6):
                idxs = np.random.randint(0, tam, size=128)
                pp, pv = rede.passo_treino_lote(buf_x[idxs], buf_pi[idxs], buf_z[idxs], lr=0.008)
                perdas_p.append(pp)
                perdas_v.append(pv)

        if ep % max(1, num_partidas // 5) == 0 or ep == num_partidas:
            elapsed = time.perf_counter() - inicio
            mp = sum(perdas_p[-60:]) / max(1, len(perdas_p[-60:]))
            mv = sum(perdas_v[-60:]) / max(1, len(perdas_v[-60:]))
            print(
                f"[AlphaZero] Partida {ep:4d}/{num_partidas} | "
                f"Perda Política: {mp:.3f} | Perda Valor: {mv:.4f} | Tempo: {elapsed:.1f}s"
            )

    rede.salvar(CAMINHO_PESOS_AZ)
    tam_kb = os.path.getsize(CAMINHO_PESOS_AZ) / 1024.0
    print(f"[AlphaZero] Concluído! Pesos salvos em {CAMINHO_PESOS_AZ} ({tam_kb:.1f} KB).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Treinamento local de Aprendizado por Reforço para Othello.")
    parser.add_argument(
        "--alvo",
        choices=["todos", "ntuple", "dqn", "alphazero"],
        default="todos",
        help="Qual modelo treinar.",
    )
    parser.add_argument("--partidas-ntuple", type=int, default=3000)
    parser.add_argument("--partidas-dqn", type=int, default=400)
    parser.add_argument("--partidas-az", type=int, default=100)
    parser.add_argument("--do-zero", action="store_true", help="Ignora pesos salvos e treina do zero.")
    args = parser.parse_args()

    carregar = not args.do_zero
    if args.alvo in ("todos", "ntuple"):
        treinar_ntuple(args.partidas_ntuple, carregar_existente=carregar)
    if args.alvo in ("todos", "dqn"):
        treinar_dqn(args.partidas_dqn, carregar_existente=carregar)
    if args.alvo in ("todos", "alphazero"):
        treinar_alphazero(args.partidas_az, carregar_existente=carregar)


if __name__ == "__main__":
    main()
