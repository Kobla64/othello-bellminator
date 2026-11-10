"""Módulo para execução e teste local do jogador Bellminator contra JogadorAleatorio."""

from proxies import compara_ais, JogadorAleatorio
from Bellminator.jogador import cria_jogador


def main() -> None:
    print("Iniciando testes locais (Bellminator vs. JogadorAleatorio)...")
    print("Executando 10 partidas de teste...\n")

    resultado = compara_ais(
        cria_jogador,
        JogadorAleatorio,
        partidas=10,
        nome_1="Bellminator",
        nome_2="JogadorAleatorio",
        retornar_detalhes=True,
    )

    if not isinstance(resultado, dict):
        print(f"Resultado inesperado da execução: {resultado}")
        return

    vitorias_bellminator = resultado["vitorias"][0]
    derrotas_bellminator = resultado["vitorias"][1]
    empates = resultado["empates"]

    total_pecas_bellminator = resultado["total_pecas"][0]
    total_pecas_oponente = resultado["total_pecas"][1]
    saldo_pecas_bellminator = resultado["saldo_pecas"][0]

    derrotas_tec_bellminator = resultado["derrotas_tecnicas"][0]
    derrotas_tec_oponente = resultado["derrotas_tecnicas"][1]

    print("=" * 50)
    print("              RESUMO DAS PARTIDAS")
    print("=" * 50)
    print(f"Status da execução:           {resultado['status']}")
    print(f"Partidas contabilizadas:      {resultado['partidas_contabilizadas']}")
    print()
    print("--- RESULTADOS (Bellminator) ---")
    print(f"Vitórias:                     {vitorias_bellminator}")
    print(f"Derrotas:                     {derrotas_bellminator}")
    print(f"Empates:                      {empates}")
    print()
    print("--- CONTAGEM DE PEÇAS ---")
    print(f"Total de peças (Bellminator): {total_pecas_bellminator}")
    print(f"Total de peças (Oponente):    {total_pecas_oponente}")
    print(f"Saldo de peças:               {saldo_pecas_bellminator:+d}")
    print()
    print("--- DERROTAS TÉCNICAS ---")
    print(f"Bellminator:                  {derrotas_tec_bellminator}")
    print(f"Oponente:                     {derrotas_tec_oponente}")
    print("=" * 50)


if __name__ == "__main__":
    main()
