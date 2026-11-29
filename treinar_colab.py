"""Script de treinamento em larga escala para Google Colab (GPU/TPU) e pós-1º turno.

Recursos incluídos:
1. Treinamento em GPU/TPU com PyTorch para `bot_dqn` e `bot_alphazero_v1`, exportando
   os pesos no formato `.npz` leve (NumPy puro) para inferência ultra-rápida (< 150 ms).
2. Treinamento massivo da Rede N-Tuple TD(lambda) do `Bellminator` (self-play + currículo).
3. Treinador de registros oficiais do 1º turno (Regra 5 da competição PMR3541): lê o arquivo
   de partidas gerado por `compara_ais` e treina os modelos com aumento de 8 simetrias!

Como usar no Google Colab:
    1. Faça upload da pasta do projeto (ou clone o repositório no Colab).
    2. Selecione Runtime -> GPU (T4/L4/A100) ou TPU.
    3. Execute:
       !python treinar_colab.py --modo todos --epocas 40 --partidas-ntuple 25000
    4. Após o 1º turno, para treinar nos registros publicados:
       !python treinar_colab.py --modo registros --arquivo-log registros_turno1.txt
    5. Baixe `Bellminator/pesos_ntuple.npz`, `bots/pesos_dqn.npz` e `bots/pesos_alphazero.npz`.
"""

import argparse
import ast
import importlib
import os
import random
import time
from typing import Any
import numpy as np

from Bellminator.jogador import CAMINHO_PESOS_PADRAO
from Bellminator.motor_bitboard import (
    BIT_PARA_INDICE,
    COORD_PARA_BIT,
    INICIAL_BRANCAS,
    INICIAL_PRETAS,
    SIMETRIAS_INDICE,
    aplicar_jogada,
    movimentos_legais,
    transformar_bitboard,
)
from Bellminator.rede_ntuple import RedeNTuple
from bots.bot_alphazero_v1 import (
    CAMINHO_PESOS_AZ,
    DIM_TRONCO_1,
    DIM_TRONCO_2,
    DIM_VAL_OCULTA,
)
from bots.bot_dqn import (
    CAMINHO_PESOS_DQN,
    DIM_ENTRADA,
    DIM_OCULTA_1,
    DIM_OCULTA_2,
    extrair_vetor_estado,
)
from treinar_bots import _alvo_resultado, _listar_bits, treinar_ntuple
from treinar_super_bot import (
    CAMINHO_PESOS_V2,
    construir_livro_aberturas,
    treinar_com_logs,
    treinar_selfplay_profundo,
)
from Bellminator.rede_ntuple import NUM_ESTAGIOS, TOTAL_PESOS_ESTAGIO


def _carregar_torch() -> tuple[Any, Any, Any]:
    """Importa PyTorch dinamicamente (evita dependência obrigatória fora do Colab)."""
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    optim = importlib.import_module("torch.optim")
    return torch, nn, optim


def _detectar_dispositivo(torch: Any) -> Any:
    """Seleciona automaticamente TPU (torch_xla), GPU (CUDA) ou CPU."""
    try:
        xm = importlib.import_module("torch_xla.core.xla_model")
        disp = xm.xla_device()
        print(f"[Colab] Dispositivo detectado: TPU ({disp})")
        return disp
    except Exception:
        pass
    if torch.cuda.is_available():
        nome = torch.cuda.get_device_name(0)
        print(f"[Colab] Dispositivo detectado: GPU CUDA ({nome})")
        return torch.device("cuda")
    print("[Colab] Dispositivo detectado: CPU")
    return torch.device("cpu")


def gerar_dataset_autojogo_ntuple(
    num_partidas: int = 2000,
    usar_simetrias: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gera base de treino (X, pi_onehot, z) usando a Rede N-Tuple treinada como gerador forte."""
    print(f"[Dataset] Gerando {num_partidas} partidas de alta qualidade para treino neural...")
    rede_nt = RedeNTuple()
    nt_disponivel = rede_nt.carregar(CAMINHO_PESOS_PADRAO)
    if nt_disponivel:
        print("[Dataset] Usando Bellminator N-Tuple (2-ply/1-ply) com exploração para gerar partidas.")
    else:
        print("[Dataset] Aviso: pesos_ntuple.npz não encontrado; gerando partidas exploratórias.")

    xs: list[np.ndarray] = []
    pis: list[np.ndarray] = []
    zs: list[float] = []

    inicio = time.perf_counter()
    for ep in range(1, num_partidas + 1):
        meu = INICIAL_PRETAS
        opo = INICIAL_BRANCAS
        cor = 1
        passou = False
        lances_ep: list[tuple[int, int, int, int]] = []  # (meu, opo, bit_jogada, cor)
        eps = 0.18 if nt_disponivel else 0.35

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

            bits = _listar_bits(moves)
            if random.random() < eps or not nt_disponivel:
                escolha = random.choice(bits)
            else:
                melhor_v = -1e9
                escolha = bits[0]
                for b in bits:
                    nm, no = aplicar_jogada(meu, opo, b)
                    v = -rede_nt.avaliar_bruto(no, nm)
                    if v > melhor_v:
                        melhor_v = v
                        escolha = b

            lances_ep.append((meu, opo, escolha, cor))
            meu, opo = aplicar_jogada(meu, opo, escolha)
            meu, opo = opo, meu
            cor = -cor

        pretas = meu.bit_count() if cor == 1 else opo.bit_count()
        brancas = opo.bit_count() if cor == 1 else meu.bit_count()
        z_pretas = _alvo_resultado(pretas - brancas)

        sims = range(8) if usar_simetrias else (0,)
        for m_bb, o_bb, bit_j, c_vez in lances_ep:
            alvo = z_pretas if c_vez == 1 else -z_pretas
            idx_orig = BIT_PARA_INDICE[bit_j]
            # Amostra 2 simetrias aleatórias por posição (ou todas as 8 em datasets menores)
            amostra_s = random.sample(list(sims), k=min(2, len(sims))) if num_partidas > 800 else list(sims)
            for s in amostra_s:
                tm = transformar_bitboard(m_bb, s)
                to = transformar_bitboard(o_bb, s)
                xs.append(extrair_vetor_estado(tm, to))
                pi = np.zeros(64, dtype=np.float32)
                pi[SIMETRIAS_INDICE[s][idx_orig]] = 1.0
                pis.append(pi)
                zs.append(alvo)

        if ep % max(1, num_partidas // 5) == 0:
            print(f"[Dataset] {ep}/{num_partidas} partidas ({len(xs):,} amostras) em {time.perf_counter() - inicio:.1f}s")

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(pis, dtype=np.float32),
        np.asarray(zs, dtype=np.float32),
    )


def treinar_dqn_pytorch(x: np.ndarray, z: np.ndarray, epocas: int = 30, batch: int = 512) -> None:
    """Treina a rede DQN em GPU/TPU com PyTorch e exporta pesos para bots/pesos_dqn.npz."""
    torch, nn, optim = _carregar_torch()
    disp = _detectar_dispositivo(torch)

    modelo = nn.Sequential(
        nn.Linear(DIM_ENTRADA, DIM_OCULTA_1),
        nn.ReLU(),
        nn.Linear(DIM_OCULTA_1, DIM_OCULTA_2),
        nn.ReLU(),
        nn.Linear(DIM_OCULTA_2, 1),
        nn.Tanh(),
    ).to(disp)

    otimizador = optim.AdamW(modelo.parameters(), lr=1.5e-3, weight_decay=1e-4)
    criterio = nn.MSELoss()

    tx = torch.from_numpy(x)
    tz = torch.from_numpy(z).unsqueeze(1)
    n = tx.shape[0]

    print(f"[Colab DQN] Treinando por {epocas} épocas em {n:,} amostras...")
    for ep in range(1, epocas + 1):
        perm = torch.randperm(n)
        perda_acum = 0.0
        passos = 0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            bx = tx[idx].to(disp)
            bz = tz[idx].to(disp)
            otimizador.zero_grad()
            pred = modelo(bx)
            loss = criterio(pred, bz)
            loss.backward()
            otimizador.step()
            perda_acum += float(loss.item())
            passos += 1
        if ep % max(1, epocas // 5) == 0 or ep == epocas:
            print(f"[Colab DQN] Época {ep:3d}/{epocas} | MSE: {perda_acum / max(1, passos):.4f}")

    # Exporta exatamente no formato NumPy esperado por bots/bot_dqn.py (transposta das matrizes Linear)
    p = list(modelo.cpu().parameters())
    np.savez_compressed(
        CAMINHO_PESOS_DQN,
        w1=p[0].detach().numpy().T.astype(np.float32),
        b1=p[1].detach().numpy().astype(np.float32),
        w2=p[2].detach().numpy().T.astype(np.float32),
        b2=p[3].detach().numpy().astype(np.float32),
        w3=p[4].detach().numpy().T.astype(np.float32),
        b3=p[5].detach().numpy().astype(np.float32),
    )
    print(f"[Colab DQN] Pesos exportados para {CAMINHO_PESOS_DQN}")


def treinar_alphazero_pytorch(
    x: np.ndarray, pi: np.ndarray, z: np.ndarray, epocas: int = 35, batch: int = 512
) -> None:
    """Treina a rede dual AlphaZero (Política + Valor) em GPU/TPU e exporta para bots/pesos_alphazero.npz."""
    torch, nn, optim = _carregar_torch()
    disp = _detectar_dispositivo(torch)

    class ModeloAZ(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(DIM_ENTRADA, DIM_TRONCO_1)
            self.fc2 = nn.Linear(DIM_TRONCO_1, DIM_TRONCO_2)
            self.cabeca_p = nn.Linear(DIM_TRONCO_2, 64)
            self.cabeca_v1 = nn.Linear(DIM_TRONCO_2, DIM_VAL_OCULTA)
            self.cabeca_v2 = nn.Linear(DIM_VAL_OCULTA, 1)

        def forward(self, inp: Any) -> tuple[Any, Any]:
            h = torch.relu(self.fc1(inp))
            h = torch.relu(self.fc2(h))
            logits_p = self.cabeca_p(h)
            hv = torch.relu(self.cabeca_v1(h))
            val = torch.tanh(self.cabeca_v2(hv))
            return logits_p, val

    modelo = ModeloAZ().to(disp)
    otimizador = optim.AdamW(modelo.parameters(), lr=1.5e-3, weight_decay=1e-4)

    tx = torch.from_numpy(x)
    tpi = torch.from_numpy(pi)
    tz = torch.from_numpy(z).unsqueeze(1)
    n = tx.shape[0]

    print(f"[Colab AlphaZero] Treinando por {epocas} épocas em {n:,} amostras...")
    for ep in range(1, epocas + 1):
        perm = torch.randperm(n)
        lp_acum = 0.0
        lv_acum = 0.0
        passos = 0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            bx = tx[idx].to(disp)
            bpi = tpi[idx].to(disp)
            bz = tz[idx].to(disp)

            otimizador.zero_grad()
            logits, pred_v = modelo(bx)
            log_probs = torch.log_softmax(logits, dim=1)
            loss_p = -(bpi * log_probs).sum(dim=1).mean()
            loss_v = torch.mean((pred_v - bz) ** 2)
            loss = loss_p + loss_v
            loss.backward()
            otimizador.step()

            lp_acum += float(loss_p.item())
            lv_acum += float(loss_v.item())
            passos += 1
        if ep % max(1, epocas // 5) == 0 or ep == epocas:
            print(
                f"[Colab AlphaZero] Época {ep:3d}/{epocas} | "
                f"Perda Política: {lp_acum / max(1, passos):.3f} | "
                f"Perda Valor: {lv_acum / max(1, passos):.4f}"
            )

    m_cpu = modelo.cpu()
    np.savez_compressed(
        CAMINHO_PESOS_AZ,
        w1=m_cpu.fc1.weight.detach().numpy().T.astype(np.float32),
        b1=m_cpu.fc1.bias.detach().numpy().astype(np.float32),
        w2=m_cpu.fc2.weight.detach().numpy().T.astype(np.float32),
        b2=m_cpu.fc2.bias.detach().numpy().astype(np.float32),
        wp=m_cpu.cabeca_p.weight.detach().numpy().T.astype(np.float32),
        bp=m_cpu.cabeca_p.bias.detach().numpy().astype(np.float32),
        wv1=m_cpu.cabeca_v1.weight.detach().numpy().T.astype(np.float32),
        bv1=m_cpu.cabeca_v1.bias.detach().numpy().astype(np.float32),
        wv2=m_cpu.cabeca_v2.weight.detach().numpy().T.astype(np.float32),
        bv2=m_cpu.cabeca_v2.bias.detach().numpy().astype(np.float32),
    )
    print(f"[Colab AlphaZero] Pesos exportados para {CAMINHO_PESOS_AZ}")


# ==============================================================================
# TREINADOR DE REGISTROS OFICIAIS DO 1º TURNO (REGRA 5 DA COMPETIÇÃO)
# ==============================================================================

def treinar_com_registros_torneio(caminho_log: str, epocas_ntuple: int = 3) -> None:
    """Lê arquivos de log publicados pela competição (formato compara_ais) e treina a Rede N-Tuple."""
    if not os.path.exists(caminho_log):
        raise FileNotFoundError(f"Arquivo de registros não encontrado: {caminho_log}")

    print(f"[Registros 1º Turno] Lendo partidas de {caminho_log}...")
    partidas_jogadas: list[list[tuple[int, int]]] = []

    with open(caminho_log, "r", encoding="utf-8") as f:
        linhas = [ln.strip() for ln in f]

    jogadas_atual: list[tuple[int, int]] = []
    em_partida = False
    cabecalho = 0
    for ln in linhas:
        if ln.startswith("partida_"):
            jogadas_atual = []
            em_partida = True
            cabecalho = 2  # Próximas 2 linhas são os nomes dos jogadores
            continue
        if not em_partida:
            continue
        if cabecalho > 0:
            cabecalho -= 1
            continue
        if ln.startswith("pontuação") or ln == "":
            if jogadas_atual:
                partidas_jogadas.append(jogadas_atual)
                jogadas_atual = []
            em_partida = False
            continue
        if ln.startswith("(") and ln.endswith(")"):
            try:
                coord = ast.literal_eval(ln)
                if isinstance(coord, tuple) and len(coord) == 2:
                    jogadas_atual.append((int(coord[0]), int(coord[1])))
            except Exception:
                pass

    print(f"[Registros 1º Turno] {len(partidas_jogadas)} partidas válidas extraídas.")
    if not partidas_jogadas:
        return

    rede = RedeNTuple()
    rede.carregar(CAMINHO_PESOS_PADRAO)

    for ep in range(1, epocas_ntuple + 1):
        random.shuffle(partidas_jogadas)
        lr = 0.03 / ep
        for jogadas in partidas_jogadas:
            meu = INICIAL_PRETAS
            opo = INICIAL_BRANCAS
            cor = 1
            historico: list[tuple[int, int, int]] = []
            valida = True
            for coord in jogadas:
                moves = movimentos_legais(meu, opo)
                if moves == 0:
                    meu, opo = opo, meu
                    cor = -cor
                    moves = movimentos_legais(meu, opo)
                bit = COORD_PARA_BIT.get(coord, 0)
                if (bit & moves) == 0:
                    valida = False
                    break
                historico.append((meu, opo, cor))
                meu, opo = aplicar_jogada(meu, opo, bit)
                meu, opo = opo, meu
                cor = -cor
            if valida and historico:
                pretas = meu.bit_count() if cor == 1 else opo.bit_count()
                brancas = opo.bit_count() if cor == 1 else meu.bit_count()
                rede.atualizar_partida_td(historico, pretas - brancas, taxa_aprendizado=lr, lambd=0.7)
        print(f"[Registros 1º Turno] Época {ep}/{epocas_ntuple} concluída.")

    rede.salvar(CAMINHO_PESOS_PADRAO)
    print(f"[Registros 1º Turno] Pesos atualizados salvos em {CAMINHO_PESOS_PADRAO}!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Treinamento em GPU/TPU (Google Colab) para Othello.")
    parser.add_argument(
        "--modo",
        choices=["todos", "ntuple", "dqn", "alphazero", "registros"],
        default="todos",
    )
    parser.add_argument("--minutos-ntuple", type=float, default=15.0, help="Minutos de self-play profundo em C para N-Tuple v2.")
    parser.add_argument("--partidas-dataset", type=int, default=2000)
    parser.add_argument("--epocas", type=int, default=35)
    parser.add_argument("--arquivo-log", type=str, default="log_partidas_jogada.txt")
    args = parser.parse_args()

    if args.modo == "registros":
        rede = RedeNTuple()
        rede.carregar(CAMINHO_PESOS_V2)
        acc = np.zeros((NUM_ESTAGIOS, TOTAL_PESOS_ESTAGIO), dtype=np.float32)
        partidas = treinar_com_logs(rede, acc, args.arquivo_log, epocas=8)
        rede.salvar(CAMINHO_PESOS_V2)
        construir_livro_aberturas(rede, partidas, max_posicoes=420)
        return

    if args.modo in ("todos", "ntuple"):
        rede = RedeNTuple()
        rede.carregar(CAMINHO_PESOS_V2)
        acc = np.zeros((NUM_ESTAGIOS, TOTAL_PESOS_ESTAGIO), dtype=np.float32)
        partidas_log = treinar_com_logs(rede, acc, args.arquivo_log, epocas=6) if os.path.exists(args.arquivo_log) else []
        treinar_selfplay_profundo(rede, acc, tempo_segundos=args.minutos_ntuple * 60.0, prof_busca=4)
        construir_livro_aberturas(rede, partidas_log, max_posicoes=420)

    if args.modo in ("todos", "dqn", "alphazero"):
        x, pi, z = gerar_dataset_autojogo_ntuple(args.partidas_dataset)
        if args.modo in ("todos", "dqn"):
            treinar_dqn_pytorch(x, z, epocas=args.epocas)
        if args.modo in ("todos", "alphazero"):
            treinar_alphazero_pytorch(x, pi, z, epocas=args.epocas)


if __name__ == "__main__":
    main()
