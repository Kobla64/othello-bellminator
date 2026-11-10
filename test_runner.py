"""Módulo para execução e teste local de confrontos entre IAs de Othello."""

import importlib
from proxies import compara_ais

# =====================================================================
# ⚙️ CONFIGURAÇÃO DO DUELO (Altere apenas estas linhas)
# =====================================================================
BOT_1_PATH = "Bellminator.jogador"
BOT_2_PATH = "bots.bot_random"
NUM_PARTIDAS = 10  # Precisa ser um número par (ex: 10, 50, 100)
# =====================================================================


def main() -> None:
    # Carrega os módulos dinamicamente pelos caminhos
    bot1 = importlib.import_module(BOT_1_PATH)
    bot2 = importlib.import_module(BOT_2_PATH)

    nome1 = BOT_1_PATH.split(".")[-1]
    nome2 = BOT_2_PATH.split(".")[-1]

    def callback_erro(motivo: str, indice: int) -> None:
        """Exibe mensagens de erro ou falhas técnicas diretamente no terminal."""
        nome_jogador = nome1 if indice == 0 else nome2
        print(f"[ERRO] {nome_jogador} (jogador {indice + 1}): {motivo}")

    print(f"Iniciando testes locais ({nome1} vs. {nome2})...")
    print(f"Executando {NUM_PARTIDAS} partidas de teste...\n")

    resultado = compara_ais(
        bot1,
        bot2,
        partidas=NUM_PARTIDAS,
        erro_func=callback_erro,
        nome_1=nome1,
        nome_2=nome2,
        retornar_detalhes=True,
    )

    if not isinstance(resultado, dict):
        print(f"Resultado inesperado da execução: {resultado}")
        return

    print("=" * 50)
    print("              RESUMO DAS PARTIDAS")
    print("=" * 50)
    print(f"Status da execução:           {resultado['status']}")
    print(f"Partidas contabilizadas:      {resultado['partidas_contabilizadas']}")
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
    print("=" * 50)


if __name__ == "__main__":
    main()
