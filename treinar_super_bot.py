"""Pipeline avançado de treinamento (Destilação de Logs + Self-Play Profundo em C + Livro).

Fases do treinamento:
1. Destilação por margem (Pairwise Ranking) + TD(lambda) com AdaGrad sobre todas as
   partidas válidas de `log_partidas_jogada.txt` (aprendendo com Jupiter e Rita).
2. Self-play com busca profunda Alpha-Beta em C (profundidade 4-5 + fim de jogo exato
   <= 13 vazios) e atualização TD(lambda) simétrica.
3. Geração do livro profundo de aberturas (`Bellminator/livro_aberturas.npz`) avaliado
   em profundidade alta (prof. 10-11) sobre as linhas iniciais e posições críticas de
   Jupiter e Rita.

Uso:
    ./.venv/bin/python treinar_super_bot.py --minutos 4
    ./.venv/bin/python treinar_super_bot.py --minutos 60   # Treino longo (Notebook/Colab)
"""

import argparse
import ast
from collections import Counter
import math
import os
import random
import time
import numpy as np

from Bellminator.motor_bitboard import (
    BIT_PARA_INDICE,
    COORD_PARA_BIT,
    INICIAL_BRANCAS,
    INICIAL_PRETAS,
    SIMETRIAS_INDICE,
    aplicar_jogada,
    estado_canonico,
    movimentos_legais,
)
from Bellminator.motor_c_wrapper import (
    MOTOR_NATIVO_OK,
    TT_FIM_MASK,
    alocar_tt_busca,
    alocar_tt_fim,
    avaliar_ntuple_nativo,
    buscar_melhor_jogada_nativo,
    resolver_fim_nativo,
)
from Bellminator.rede_ntuple import (
    NUM_ESTAGIOS,
    TOTAL_PESOS_ESTAGIO,
    RedeNTuple,
)

_DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
CAMINHO_PESOS_V2 = os.path.join(_DIR_ATUAL, "Bellminator", "pesos_ntuple.npz")
CAMINHO_LIVRO_V2 = os.path.join(_DIR_ATUAL, "Bellminator", "livro_aberturas.npz")
CAMINHO_LOG_PADRAO = os.path.join(_DIR_ATUAL, "log_partidas_jogada.txt")


def _listar_bits(moves: int) -> list[int]:
    bits: list[int] = []
    m = moves
    while m:
        lsb = m & -m
        m ^= lsb
        bits.append(lsb)
    return bits


def _avaliar_rapido(rede: RedeNTuple, meu: int, opo: int) -> float:
    if MOTOR_NATIVO_OK:
        return avaliar_ntuple_nativo(meu, opo, rede.pesos_planos)
    return rede.avaliar_bruto(meu, opo)


def _atualizar_partida_td_c(
    rede: RedeNTuple,
    historico: list[tuple[int, int, int]],
    diferenca_pretas: int,
    taxa_aprendizado: float,
    lambd: float,
    adagrad_acc: np.ndarray,
) -> float:
    """Atualização TD(lambda) reversa usando AdaGrad e avaliação nativa em C."""
    if not historico:
        return 0.0

    if diferenca_pretas > 0:
        z_pretas = 0.72 + 0.28 * (diferenca_pretas / 64.0)
    elif diferenca_pretas < 0:
        z_pretas = -0.72 + 0.28 * (diferenca_pretas / 64.0)
    else:
        z_pretas = 0.0

    erro_total = 0.0
    alvo_pretas = z_pretas

    for meu, opo, cor in reversed(historico):
        alvo_atual = alvo_pretas if cor == 1 else -alvo_pretas
        bruto = _avaliar_rapido(rede, meu, opo)
        pred = math.tanh(max(-20.0, min(20.0, bruto)))
        erro = alvo_atual - pred
        grad_tanh = max(0.05, 1.0 - pred * pred)
        rede.aplicar_gradiente_simetrico(meu, opo, erro * grad_tanh, taxa_aprendizado, adagrad_acc)
        erro_total += abs(erro)

        bruto_novo = _avaliar_rapido(rede, meu, opo)
        v_atual = math.tanh(max(-20.0, min(20.0, bruto_novo)))
        v_pretas = v_atual if cor == 1 else -v_atual
        alvo_pretas = (1.0 - lambd) * v_pretas + lambd * alvo_pretas

    return erro_total / len(historico)


def carregar_partidas_log(
    caminho_log: str,
) -> list[tuple[str, str, list[tuple[int, int]], int]]:
    """Extrai todas as partidas válidas completas de `log_partidas_jogada.txt`."""
    if not os.path.exists(caminho_log):
        raise FileNotFoundError(f"Arquivo de log não encontrado: {caminho_log}")

    with open(caminho_log, "r", encoding="utf-8") as f:
        raw = f.read()

    partidas: list[tuple[str, str, list[tuple[int, int]], int]] = []
    for bloco in raw.split("\n\n"):
        linhas = [ln.strip() for ln in bloco.strip().splitlines() if ln.strip()]
        if len(linhas) < 5 or not linhas[0].startswith("partida_"):
            continue
        final = linhas[-1]
        if not final.startswith("pontuação"):
            continue
        preto = linhas[1]
        branco = linhas[2]
        jogadas: list[tuple[int, int]] = []
        for ln in linhas[3:-1]:
            if ln.startswith("("):
                try:
                    c = ast.literal_eval(ln)
                    if isinstance(c, tuple) and len(c) == 2:
                        jogadas.append((int(c[0]), int(c[1])))
                except Exception:
                    pass
        try:
            pts_preto = int(final.split(":")[-1].strip())
        except ValueError:
            continue
        partidas.append((preto, branco, jogadas, pts_preto))

    return partidas


# ==============================================================================
# FASE 1: DESTILAÇÃO DOS LOGS DO 1º TURNO (JUPITER & RITA) + TD(lambda) ADAGRAD
# ==============================================================================

def treinar_com_logs(
    rede: RedeNTuple,
    adagrad_acc: np.ndarray,
    caminho_log: str,
    epocas: int = 8,
) -> list[tuple[str, str, list[tuple[int, int]], int]]:
    """Destila preferências de jogadas e valores finais das partidas reais do torneio."""
    partidas = carregar_partidas_log(caminho_log)
    print(f"[Fase 1 - Logs] {len(partidas)} partidas válidas carregadas de {os.path.basename(caminho_log)}.")

    # Pré-processa trajetórias em bitboards para máxima velocidade
    trajetorias: list[tuple[str, str, int, list[tuple[int, int, int, int]]]] = []
    for preto, branco, jogadas, pts_preto in partidas:
        meu, opo, cor = INICIAL_PRETAS, INICIAL_BRANCAS, 1
        hist: list[tuple[int, int, int, int]] = []
        valida = True
        for coord in jogadas:
            mv = movimentos_legais(meu, opo)
            if mv == 0:
                meu, opo, cor = opo, meu, -cor
                mv = movimentos_legais(meu, opo)
            bit = COORD_PARA_BIT.get(coord, 0)
            if (bit & mv) == 0:
                valida = False
                break
            hist.append((meu, opo, cor, bit))
            meu, opo = aplicar_jogada(meu, opo, bit)
            meu, opo, cor = opo, meu, -cor
        if valida and hist:
            diff_pretas = pts_preto - (64 - pts_preto)
            # Calcula placar exato real pelo tabuleiro final (caso haja casas vazias)
            p_final = meu.bit_count() if cor == 1 else opo.bit_count()
            b_final = opo.bit_count() if cor == 1 else meu.bit_count()
            diff_pretas = p_final - b_final
            trajetorias.append((preto, branco, diff_pretas, hist))

    t0 = time.perf_counter()
    for ep in range(1, epocas + 1):
        random.shuffle(trajetorias)
        erro_soma = 0.0
        pares_distilados = 0
        lr_td = 0.14 if ep <= 2 else (0.09 if ep <= 5 else 0.05)
        lr_rank = 0.10 if ep <= 3 else 0.05

        for preto, branco, diff_pretas, hist in trajetorias:
            # 1a. Destilação por margem (Pairwise Ranking) nas jogadas de Jupiter e vitórias de Rita
            for meu, opo, cor, bit_escolhido in hist:
                quem = preto if cor == 1 else branco
                peso_prof = 0.0
                if quem == "Jupiter":
                    peso_prof = 1.0
                elif quem == "Rita" and ((cor == 1 and diff_pretas > 0) or (cor == -1 and diff_pretas < 0)):
                    peso_prof = 0.40
                if peso_prof <= 0.0:
                    continue

                mv = movimentos_legais(meu, opo)
                if (mv & (mv - 1)) == 0:
                    continue
                nm_star, no_star = aplicar_jogada(meu, opo, bit_escolhido)
                v_star = -_avaliar_rapido(rede, no_star, nm_star)
                margem = 0.08

                m = mv
                while m:
                    lsb = m & -m
                    m ^= lsb
                    if lsb == bit_escolhido:
                        continue
                    nm_i, no_i = aplicar_jogada(meu, opo, lsb)
                    v_i = -_avaliar_rapido(rede, no_i, nm_i)
                    if v_star < v_i + margem:
                        violacao = min(1.0, (v_i + margem) - v_star)
                        g = peso_prof * violacao
                        # Aumenta -V(no_star, nm_star) -> reduz V(no_star, nm_star)
                        rede.aplicar_gradiente_simetrico(no_star, nm_star, -g, lr_rank, adagrad_acc)
                        # Reduz -V(no_i, nm_i) -> aumenta V(no_i, nm_i)
                        rede.aplicar_gradiente_simetrico(no_i, nm_i, g, lr_rank, adagrad_acc)
                        pares_distilados += 1

            # 1b. Atualização TD(lambda) sobre o desfecho real da partida
            hist_td = [(m_bb, o_bb, c_v) for m_bb, o_bb, c_v, _ in hist]
            erro_soma += _atualizar_partida_td_c(
                rede, hist_td, diff_pretas, taxa_aprendizado=lr_td, lambd=0.70, adagrad_acc=adagrad_acc
            )

        print(
            f"[Fase 1 - Logs] Época {ep:2d}/{epocas} | Erro TD médio: {erro_soma / max(1, len(trajetorias)):.4f} | "
            f"Pares ranking ajustados: {pares_distilados:,} | Tempo: {time.perf_counter() - t0:.1f}s"
        )

    return partidas


# ==============================================================================
# FASE 2: SELF-PLAY PROFUNDO COM MOTOR C (PROF. 4-5 + FIM EXATO <= 13 VAZIOS)
# ==============================================================================

def treinar_selfplay_profundo(
    rede: RedeNTuple,
    adagrad_acc: np.ndarray,
    tempo_segundos: float,
    prof_busca: int = 4,
) -> int:
    """Executa self-play usando o motor nativo em C (prof. 4-5 + fim exato <= 13)."""
    if not MOTOR_NATIVO_OK:
        print("[Fase 2 - SelfPlay] Aviso: motor C indisponível; abortando fase rápida.")
        return 0

    print(
        f"[Fase 2 - SelfPlay] Iniciando self-play profundo em C "
        f"(prof={prof_busca}, fim exato<=13, orçamento={tempo_segundos:.0f}s)..."
    )

    tt_tam = 1 << 17  # 131.072 entradas (2 MB, ultrarrápido no cache L3)
    tt_mask = tt_tam - 1
    tt_buf = alocar_tt_busca(tt_tam)
    tt_fim = alocar_tt_fim()

    inicio = time.perf_counter()
    limite = inicio + tempo_segundos
    ep = 0
    erros: list[float] = []
    idade_tt = 1

    while time.perf_counter() < limite:
        ep += 1
        progresso = min(1.0, (time.perf_counter() - inicio) / max(1.0, tempo_segundos))
        epsilon = 0.14 * (1.0 - 0.80 * progresso) + 0.03
        lr = 0.09 * (1.0 - 0.65 * progresso) + 0.03

        meu = INICIAL_PRETAS
        opo = INICIAL_BRANCAS
        cor = 1
        passou = False
        historico: list[tuple[int, int, int]] = []

        # Variedade de aberturas: 2 a 6 lances aleatórios iniciais
        r = random.random()
        lances_aleatorios = 2 if r < 0.45 else (4 if r < 0.80 else (6 if r < 0.92 else 0))
        passo = 0

        while True:
            mv = movimentos_legais(meu, opo)
            if mv == 0:
                if passou:
                    break
                passou = True
                meu, opo = opo, meu
                cor = -cor
                continue
            passou = False

            historico.append((meu, opo, cor))
            vazios = 64 - (meu | opo).bit_count()

            if passo < lances_aleatorios or (vazios > 14 and random.random() < epsilon):
                bits = _listar_bits(mv)
                bit_j = random.choice(bits)
            elif vazios <= 13:
                casa, _, _, abortado = resolver_fim_nativo(
                    meu, opo, -64, 64, 250_000, tt_fim, TT_FIM_MASK
                )
                if not abortado and 0 <= casa < 64 and ((mv >> casa) & 1):
                    bit_j = 1 << casa
                else:
                    idade_tt = (idade_tt % 250) + 1
                    casa, _, _, _ = buscar_melhor_jogada_nativo(
                        meu, opo, prof_busca + 1, 25_000, rede.pesos_planos, tt_buf, tt_mask, idade_tt
                    )
                    bit_j = 1 << casa
            else:
                idade_tt = (idade_tt % 250) + 1
                p_atual = prof_busca + (1 if vazios <= 24 else 0)
                casa, _, _, _ = buscar_melhor_jogada_nativo(
                    meu, opo, p_atual, 18_000, rede.pesos_planos, tt_buf, tt_mask, idade_tt
                )
                bit_j = 1 << casa

            meu, opo = aplicar_jogada(meu, opo, bit_j)
            meu, opo = opo, meu
            cor = -cor
            passo += 1

        pretas = meu.bit_count() if cor == 1 else opo.bit_count()
        brancas = opo.bit_count() if cor == 1 else meu.bit_count()
        erro = _atualizar_partida_td_c(
            rede, historico, pretas - brancas, taxa_aprendizado=lr, lambd=0.70, adagrad_acc=adagrad_acc
        )
        erros.append(erro)

        if ep % 250 == 0:
            tt_fim.fill(0)
            elapsed = time.perf_counter() - inicio
            err_med = sum(erros[-200:]) / len(erros[-200:])
            print(
                f"[Fase 2 - SelfPlay] Partida {ep:5d} | Erro TD médio: {err_med:.4f} | "
                f"Tempo: {elapsed:.1f}s ({ep / elapsed:.1f} partidas prof-{prof_busca}/s)"
            )
            rede.salvar(CAMINHO_PESOS_V2)

    rede.salvar(CAMINHO_PESOS_V2)
    print(f"[Fase 2 - SelfPlay] Concluído: {ep} partidas profundas jogadas.")
    return ep


# ==============================================================================
# FASE 3: CONSTRUÇÃO DO LIVRO PROFUNDO DE ABERTURAS (PROFUNDIDADE 10-11 EM C)
# ==============================================================================

def construir_livro_aberturas(
    rede: RedeNTuple,
    partidas_log: list[tuple[str, str, list[tuple[int, int]], int]],
    max_posicoes: int = 380,
) -> None:
    """Pré-computa jogadas de profundidade 10-11 em C para posições iniciais e de Jupiter/Rita."""
    if not MOTOR_NATIVO_OK:
        print("[Fase 3 - Livro] Motor C indisponível; pulando construção do livro.")
        return

    print("[Fase 3 - Livro] Coletando posições canônicas de abertura e confrontos contra Jupiter/Rita...")
    contagem: Counter[tuple[int, int]] = Counter()

    # 1. Garante que a árvore simétrica inicial completa (plies 0..5) esteja no livro
    fila: list[tuple[int, int, int]] = [(INICIAL_PRETAS, INICIAL_BRANCAS, 0)]
    visitados_init: set[tuple[int, int]] = set()
    while fila:
        meu, opo, ply = fila.pop(0)
        mc, oc, _ = estado_canonico(meu, opo)
        if (mc, oc) in visitados_init:
            continue
        visitados_init.add((mc, oc))
        contagem[(mc, oc)] += 1000 - ply * 100
        if ply >= 5:
            continue
        mv = movimentos_legais(meu, opo)
        for b in _listar_bits(mv):
            nm, no = aplicar_jogada(meu, opo, b)
            fila.append((no, nm, ply + 1))

    # 2. Adiciona posições frequentes (plies 6..14) de Jupiter e Rita nos logs oficiais
    for preto, branco, jogadas, _ in partidas_log:
        if preto not in ("Jupiter", "Rita") and branco not in ("Jupiter", "Rita"):
            continue
        meu, opo, cor = INICIAL_PRETAS, INICIAL_BRANCAS, 1
        for ply, coord in enumerate(jogadas[:15]):
            mv = movimentos_legais(meu, opo)
            if mv == 0:
                meu, opo, cor = opo, meu, -cor
                mv = movimentos_legais(meu, opo)
            bit = COORD_PARA_BIT.get(coord, 0)
            if (bit & mv) == 0:
                break
            if 5 <= ply <= 14:
                mc, oc, _ = estado_canonico(meu, opo)
                peso = 3 if "Jupiter" in (preto, branco) else 1
                contagem[(mc, oc)] += peso
            meu, opo = aplicar_jogada(meu, opo, bit)
            meu, opo, cor = opo, meu, -cor

    alvos = [pos for pos, _ in contagem.most_common(max_posicoes)]
    print(f"[Fase 3 - Livro] Avaliando {len(alvos)} posições canônicas em profundidade 10-11...")

    tt_buf = alocar_tt_busca()
    tt_mask = (len(tt_buf) // 24) - 1
    idade_tt = 1
    t0 = time.perf_counter()

    chaves_m: list[int] = []
    chaves_o: list[int] = []
    best1_arr: list[int] = []
    best2_arr: list[int] = []

    for idx_pos, (mc, oc) in enumerate(alvos, start=1):
        mv = movimentos_legais(mc, oc)
        bits = _listar_bits(mv)
        if not bits:
            continue
        if len(bits) == 1:
            chaves_m.append(mc)
            chaves_o.append(oc)
            best1_arr.append(BIT_PARA_INDICE[bits[0]])
            best2_arr.append(255)
            continue

        avaliacoes: list[tuple[float, int]] = []
        orc_filho = 120_000 if len(bits) <= 6 else 70_000
        for b in bits:
            nm, no = aplicar_jogada(mc, oc, b)
            idade_tt = (idade_tt % 250) + 1
            _, val_opo, _, _ = buscar_melhor_jogada_nativo(
                no, nm, 9, orc_filho, rede.pesos_planos, tt_buf, tt_mask, idade_tt
            )
            avaliacoes.append((-val_opo, BIT_PARA_INDICE[b]))

        avaliacoes.sort(key=lambda x: x[0], reverse=True)
        b1_val, b1_idx = avaliacoes[0]
        b2_idx = 255
        if len(avaliacoes) >= 2 and (b1_val - avaliacoes[1][0]) <= 0.06:
            b2_idx = avaliacoes[1][1]

        chaves_m.append(mc)
        chaves_o.append(oc)
        best1_arr.append(b1_idx)
        best2_arr.append(b2_idx)

        if idx_pos % 80 == 0 or idx_pos == len(alvos):
            print(f"[Fase 3 - Livro] {idx_pos}/{len(alvos)} posições resolvidas em {time.perf_counter() - t0:.1f}s")

    np.savez_compressed(
        CAMINHO_LIVRO_V2,
        chaves_m=np.asarray(chaves_m, dtype=np.uint64),
        chaves_o=np.asarray(chaves_o, dtype=np.uint64),
        best1=np.asarray(best1_arr, dtype=np.uint8),
        best2=np.asarray(best2_arr, dtype=np.uint8),
    )
    tam_kb = os.path.getsize(CAMINHO_LIVRO_V2) / 1024.0
    print(f"[Fase 3 - Livro] Salvo em {CAMINHO_LIVRO_V2} ({len(chaves_m)} entradas, {tam_kb:.1f} KB).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Treinamento avançado do Bellminator v2.")
    parser.add_argument("--minutos", type=float, default=3.5, help="Duração da fase de self-play em minutos.")
    parser.add_argument("--epocas-logs", type=int, default=6, help="Épocas sobre os logs do torneio.")
    parser.add_argument("--prof", type=int, default=4, help="Profundidade da busca no self-play.")
    parser.add_argument("--log", type=str, default=CAMINHO_LOG_PADRAO, help="Caminho do log de partidas.")
    parser.add_argument("--do-zero", action="store_true", help="Reinicia pesos N-Tuple do zero.")
    parser.add_argument("--sem-livro", action="store_true", help="Pula geração do livro de aberturas.")
    args = parser.parse_args()

    rede = RedeNTuple()
    if not args.do_zero and rede.carregar(CAMINHO_PESOS_V2):
        print(f"[Treino v2] Pesos v2 carregados de {CAMINHO_PESOS_V2}.")
    else:
        print("[Treino v2] Iniciando novos pesos N-Tuple v2 (10 estágios + canto_2x5).")

    adagrad_acc = np.zeros((NUM_ESTAGIOS, TOTAL_PESOS_ESTAGIO), dtype=np.float32)

    partidas_log: list[tuple[str, str, list[tuple[int, int]], int]] = []
    if os.path.exists(args.log):
        partidas_log = treinar_com_logs(rede, adagrad_acc, args.log, epocas=args.epocas_logs)
        rede.salvar(CAMINHO_PESOS_V2)

    if args.minutos > 0.0:
        treinar_selfplay_profundo(rede, adagrad_acc, tempo_segundos=args.minutos * 60.0, prof_busca=args.prof)

    if not args.sem_livro:
        construir_livro_aberturas(rede, partidas_log, max_posicoes=380)

    tam_mb = os.path.getsize(CAMINHO_PESOS_V2) / (1024.0 * 1024.0)
    print(f"\n[Treino v2] Finalizado! Pesos em {CAMINHO_PESOS_V2} ({tam_mb:.2f} MB).")


if __name__ == "__main__":
    main()
