"""Módulo para execução de duelos, torneios internos e auditoria de tempo entre IAs de Othello.

Uso:
    python test_runner.py                         # Executa o duelo configurado abaixo
    python test_runner.py --torneio               # Executa torneio todos-contra-todos (6 partidas/duelo)
    python test_runner.py --torneio --partidas 10 # Torneio com 10 partidas por confronto
    python test_runner.py --auditar-tempo         # Audita estritamente todos os limites de tempo (PDF)
"""

import argparse
import importlib
import time
from othello import Othello
from proxies import compara_ais

# =====================================================================
# ⚙️ CONFIGURAÇÃO DO DUELO (Altere apenas estas linhas)
# =====================================================================
BOT_1_PATH = "Bellminator.jogador"
BOT_2_PATH = "bots.bot_heuristic"
NUM_PARTIDAS = 10  # Precisa ser um número par (ex: 10, 50, 100)

LISTA_BOTS_TORNEIO = [
    ("Bellminator", "Bellminator.jogador"),
    ("Heuristico", "bots.bot_heuristic"),
    ("DQN", "bots.bot_dqn"),
    ("AlphaZero", "bots.bot_alphazero_v1"),
    ("Aleatorio", "bots.bot_random"),
]
# =====================================================================


def _nome_bot(caminho: str) -> str:
    if caminho.startswith("Bellminator"):
        return "Bellminator"
    return caminho.split(".")[-1]


def executar_duelo(path_1: str, path_2: str, num_partidas: int) -> None:
    """Executa um confronto direto entre dois bots modulares via importlib."""
    bot1 = importlib.import_module(path_1)
    bot2 = importlib.import_module(path_2)

    nome1 = _nome_bot(path_1)
    nome2 = _nome_bot(path_2)

    def callback_erro(motivo: str, indice: int) -> None:
        """Exibe mensagens de erro ou falhas técnicas diretamente no terminal."""
        nome_jogador = nome1 if indice == 0 else nome2
        print(f"[ERRO] {nome_jogador} (jogador {indice + 1}): {motivo}")

    print(f"Iniciando testes locais ({nome1} vs. {nome2})...")
    print(f"Executando {num_partidas} partidas de teste...\n")

    t0 = time.perf_counter()
    resultado = compara_ais(
        bot1,
        bot2,
        partidas=num_partidas,
        erro_func=callback_erro,
        nome_1=nome1,
        nome_2=nome2,
        retornar_detalhes=True,
    )
    duracao = time.perf_counter() - t0

    if not isinstance(resultado, dict):
        print(f"Resultado inesperado da execução: {resultado}")
        return

    print("=" * 54)
    print("              RESUMO DAS PARTIDAS")
    print("=" * 54)
    print(f"Status da execução:           {resultado['status']}")
    print(f"Partidas contabilizadas:      {resultado['partidas_contabilizadas']}")
    print(f"Tempo total do confronto:     {duracao:.2f} s")
    print()
    print(f"--- RESULTADOS ({nome1} vs {nome2}) ---")
    print(f"Vitórias ({nome1}):           {resultado['vitorias'][0]}")
    print(f"Vitórias ({nome2}):           {resultado['vitorias'][1]}")
    print(f"Empates:                      {resultado['empates']}")
    print()
    print("--- CONTAGEM DE PEÇAS ---")
    print(f"Total de peças ({nome1}):     {resultado['total_pecas'][0]}")
    print(f"Total de peças ({nome2}):     {resultado['total_pecas'][1]}")
    print(f"Saldo de peças ({nome1}):     {resultado['saldo_pecas'][0]:+d}")
    print()
    print("--- DERROTAS TÉCNICAS ---")
    print(f"{nome1}:                       {resultado['derrotas_tecnicas'][0]}")
    print(f"{nome2}:                       {resultado['derrotas_tecnicas'][1]}")
    print("=" * 54)


def executar_torneio(partidas_por_confronto: int) -> None:
    """Executa um torneio todos-contra-todos usando a pontuação oficial da competição PMR3541."""
    print("=" * 72)
    print(f"   TORNEIO INTERNO OTHELLO ({partidas_por_confronto} partidas por confronto)")
    print("=" * 72)

    modulos = [(nome, importlib.import_module(path)) for nome, path in LISTA_BOTS_TORNEIO]
    tabela: dict[str, dict[str, int]] = {
        nome: {
            "pontos": 0,
            "confrontos_v": 0,
            "vitorias": 0,
            "empates": 0,
            "derrotas": 0,
            "saldo": 0,
            "tec": 0,
        }
        for nome, _ in modulos
    }

    for i in range(len(modulos)):
        for j in range(i + 1, len(modulos)):
            n1, m1 = modulos[i]
            n2, m2 = modulos[j]

            def cb_erro(motivo: str, idx: int, a: str = n1, b: str = n2) -> None:
                print(f"  [ERRO] {a if idx == 0 else b}: {motivo}")

            res = compara_ais(
                m1,
                m2,
                partidas=partidas_por_confronto,
                erro_func=cb_erro,
                nome_1=n1,
                nome_2=n2,
                retornar_detalhes=True,
            )
            if not isinstance(res, dict):
                continue

            v1, v2 = res["vitorias"]
            emp = res["empates"]
            s1, s2 = res["saldo_pecas"]
            t1, t2 = res["derrotas_tecnicas"]

            tabela[n1]["vitorias"] += v1
            tabela[n1]["derrotas"] += v2
            tabela[n1]["empates"] += emp
            tabela[n1]["saldo"] += s1
            tabela[n1]["tec"] += t1

            tabela[n2]["vitorias"] += v2
            tabela[n2]["derrotas"] += v1
            tabela[n2]["empates"] += emp
            tabela[n2]["saldo"] += s2
            tabela[n2]["tec"] += t2

            # Pontuação oficial da competição: Vitória = 2, Empate = 1, Derrota = 0
            if v1 > v2:
                tabela[n1]["pontos"] += 2
                tabela[n1]["confrontos_v"] += 1
            elif v2 > v1:
                tabela[n2]["pontos"] += 2
                tabela[n2]["confrontos_v"] += 1
            else:
                tabela[n1]["pontos"] += 1
                tabela[n2]["pontos"] += 1

            print(
                f"  {n1:<12} vs {n2:<12} -> "
                f"{v1:2d}V - {emp:2d}E - {v2:2d}D | Saldo {n1}: {s1:+4d} | Tec: ({t1},{t2})"
            )

    # Ordenação pelos critérios oficiais de desempate (PDF PMR3541)
    ranking = sorted(
        tabela.items(),
        key=lambda kv: (kv[1]["pontos"], kv[1]["confrontos_v"], kv[1]["vitorias"], kv[1]["saldo"]),
        reverse=True,
    )

    print("\n" + "=" * 72)
    print(f"{'Pos':<4} {'Bot':<14} {'Pts':>4} {'ConfV':>6} {'Vit':>5} {'Emp':>5} {'Der':>5} {'Saldo':>7} {'Tec':>4}")
    print("-" * 72)
    for pos, (nome, st) in enumerate(ranking, start=1):
        print(
            f"{pos:<4} {nome:<14} {st['pontos']:>4} {st['confrontos_v']:>6} "
            f"{st['vitorias']:>5} {st['empates']:>5} {st['derrotas']:>5} {st['saldo']:>+7d} {st['tec']:>4}"
        )
    print("=" * 72)


def auditar_limites_tempo() -> None:
    """Audita rigorosamente todos os limites de tempo exigidos pelo edital da competição."""
    print("=" * 74)
    print("   AUDITORIA DE LIMITES DE TEMPO (cria<=1000ms | jogada<=150ms | fim<=3000ms)")
    print("=" * 74)
    bot_aleatorio = importlib.import_module("bots.bot_random").cria_jogador()

    for nome, path in LISTA_BOTS_TORNEIO:
        mod = importlib.import_module(path)

        t0 = time.perf_counter()
        jogador = mod.cria_jogador()
        t_cria = (time.perf_counter() - t0) * 1000.0

        max_nova = 0.0
        max_jogada = 0.0
        soma_jogada = 0.0
        qtd_jogadas = 0
        max_notif = 0.0
        max_fim = 0.0

        for cor_bot in (1, -1):
            jogo = Othello()
            t0 = time.perf_counter()
            jogador.nova_partida(jogo, cor_bot, "auditoria")
            max_nova = max(max_nova, (time.perf_counter() - t0) * 1000.0)
            bot_aleatorio.nova_partida(jogo, -cor_bot, nome)

            while not jogo.terminou():
                cor = jogo.jogador_atual()
                if cor == cor_bot:
                    t0 = time.perf_counter()
                    jog = jogador.escolhe_jogada(jogo)
                    dt = (time.perf_counter() - t0) * 1000.0
                    max_jogada = max(max_jogada, dt)
                    soma_jogada += dt
                    qtd_jogadas += 1
                    jogo_dep = jogo.joga(jog)

                    t0 = time.perf_counter()
                    jogador.informa_propria_jogada(jogo, jog, jogo_dep)
                    max_notif = max(max_notif, (time.perf_counter() - t0) * 1000.0)
                else:
                    jog = bot_aleatorio.escolhe_jogada(jogo)
                    jogo_dep = jogo.joga(jog)

                    t0 = time.perf_counter()
                    jogador.informa_jogada_oponente(jogo, jog, jogo_dep)
                    max_notif = max(max_notif, (time.perf_counter() - t0) * 1000.0)
                jogo = jogo_dep

            t0 = time.perf_counter()
            jogador.informa_fim(jogo)
            max_fim = max(max_fim, (time.perf_counter() - t0) * 1000.0)

        media_jogada = soma_jogada / max(1, qtd_jogadas)
        ok = (t_cria < 1000.0) and (max_nova < 150.0) and (max_jogada < 150.0) and (max_notif < 150.0) and (max_fim < 3000.0)
        status = "APROVADO" if ok else "ATENÇÃO!"
        print(
            f"  {nome:<12} | cria:{t_cria:5.1f}ms | nova:{max_nova:4.1f}ms | "
            f"jog(med/max):{media_jogada:5.1f}/{max_jogada:5.1f}ms | "
            f"notif:{max_notif:4.1f}ms | fim:{max_fim:5.1f}ms | [{status}]"
        )
    print("=" * 74)


def main() -> None:
    parser = argparse.ArgumentParser(description="Executor de duelos e torneios de Othello.")
    parser.add_argument("--torneio", action="store_true", help="Executa torneio todos-contra-todos.")
    parser.add_argument("--auditar-tempo", action="store_true", help="Audita tempos máximos de cada método.")
    parser.add_argument("--partidas", type=int, default=NUM_PARTIDAS, help="Número par de partidas por confronto.")
    parser.add_argument("--bot1", type=str, default=BOT_1_PATH, help="Caminho do módulo do Bot 1.")
    parser.add_argument("--bot2", type=str, default=BOT_2_PATH, help="Caminho do módulo do Bot 2.")
    args = parser.parse_args()

    if args.auditar_tempo:
        auditar_limites_tempo()
    elif args.torneio:
        executar_torneio(args.partidas)
    else:
        executar_duelo(args.bot1, args.bot2, args.partidas)


if __name__ == "__main__":
    main()
