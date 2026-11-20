"""Motor de Othello de alto desempenho baseado em Bitboards de 64 bits.

Este módulo pertence ao pacote Bellminator para garantir que o pacote seja
totalmente autocontido para submissão na competição.
"""

from typing import Any
import numpy as np

# Máscaras para evitar transbordo lateral entre colunas do tabuleiro 8x8
MASCARA_64 = 0xFFFFFFFFFFFFFFFF
MASCARA_HORIZONTAL = 0x7E7E7E7E7E7E7E7E  # Sem colunas A (0) e H (7)
MASCARA_VERTICAL = 0x00FFFFFFFFFFFF00    # Sem linhas 0 e 7
MASCARA_DIAGONAL = 0x007E7E7E7E7E7E00    # Sem bordas externas

# Máscaras estratégicas do tabuleiro
MASCARA_CANTOS = 0x8100000000000081       # (0,0), (0,7), (7,0), (7,7)
MASCARA_CASAS_X = 0x0042000000004200      # (1,1), (1,6), (6,1), (6,6)
MASCARA_CASAS_C = 0x4281000000008142      # Casas adjacentes ortogonais aos cantos
MASCARA_BORDAS = 0xFF818181818181FF       # Todas as casas da borda

# Posição inicial padrão do Othello (pretas = +1, brancas = -1)
# Pretas em (3,4)=28 e (4,3)=35; Brancas em (3,3)=27 e (4,4)=36
INICIAL_PRETAS = (1 << 28) | (1 << 35)
INICIAL_BRANCAS = (1 << 27) | (1 << 36)

# Tabela de conversão rápida: bitmask (1 << i) -> índice 0..63 e coordenada (lin, col)
BIT_PARA_INDICE: dict[int, int] = {1 << i: i for i in range(64)}
INDICE_PARA_COORD: tuple[tuple[int, int], ...] = tuple((i // 8, i % 8) for i in range(64))
BIT_PARA_COORD: dict[int, tuple[int, int]] = {1 << i: (i // 8, i % 8) for i in range(64)}
COORD_PARA_BIT: dict[tuple[int, int], int] = {(i // 8, i % 8): 1 << i for i in range(64)}

# Pesos de potências de 2 para conversão rápida de matriz 8x8 -> inteiro de 64 bits
_PESOS_BITS = (1 << np.arange(64, dtype=object)).reshape(8, 8)


def extrair_tabuleiro_np(objeto: Any) -> np.ndarray:
    """Extrai o tabuleiro numpy (8x8) de um objeto Othello ou array numpy."""
    if hasattr(objeto, "tabuleiro"):
        return objeto.tabuleiro()
    return np.asarray(objeto, dtype=np.int8)


def jogo_para_bitboards(jogo: Any, jogador: int | None = None) -> tuple[int, int]:
    """Converte o estado do jogo Othello para bitboards (meu, oponente).

    Args:
        jogo: Instância de Othello ou matriz numpy 8x8.
        jogador: Cor de referência (+1 pretas, -1 brancas). Se None, usa jogador_atual().

    Returns:
        Tupla (meu_bb, oponente_bb) como inteiros de 64 bits.
    """
    cor: int = int(jogo.jogador_atual()) if (jogador is None and hasattr(jogo, "jogador_atual")) else (1 if jogador is None else jogador)

    # Caminho mais rápido: acessa lista interna _tabuleiro diretamente se disponível
    if hasattr(jogo, "_tabuleiro"):
        tab = jogo._tabuleiro
        meu = 0
        opo = 0
        bit = 1
        for lin in tab:
            for val in lin:
                if val == cor:
                    meu |= bit
                elif val == -cor:
                    opo |= bit
                bit <<= 1
        return meu, opo

    tab_np = extrair_tabuleiro_np(jogo)
    meu = int(np.sum(_PESOS_BITS[tab_np == cor]))
    opo = int(np.sum(_PESOS_BITS[tab_np == -cor]))
    return meu, opo


def bitboards_para_array(meu: int, opo: int) -> np.ndarray:
    """Converte bitboards (meu, opo) em vetor numpy de 64 elementos (+1 meu, -1 opo, 0 vazio)."""
    arr = np.zeros(64, dtype=np.int8)
    m = meu
    while m:
        lsb = m & -m
        arr[BIT_PARA_INDICE[lsb]] = 1
        m ^= lsb
    o = opo
    while o:
        lsb = o & -o
        arr[BIT_PARA_INDICE[lsb]] = -1
        o ^= lsb
    return arr


def movimentos_legais(meu: int, opo: int) -> int:
    """Retorna máscara de 64 bits com todas as jogadas legais para `meu` (Kogge-Stone)."""
    vazio = ~(meu | opo) & MASCARA_64
    jogadas = 0

    # Direções horizontais (Leste << 1, Oeste >> 1)
    m_h = opo & MASCARA_HORIZONTAL
    t = m_h & (meu << 1)
    t |= m_h & (t << 1)
    t |= m_h & (t << 1)
    t |= m_h & (t << 1)
    t |= m_h & (t << 1)
    t |= m_h & (t << 1)
    jogadas |= vazio & (t << 1)

    t = m_h & (meu >> 1)
    t |= m_h & (t >> 1)
    t |= m_h & (t >> 1)
    t |= m_h & (t >> 1)
    t |= m_h & (t >> 1)
    t |= m_h & (t >> 1)
    jogadas |= vazio & (t >> 1)

    # Direções verticais (Sul << 8, Norte >> 8)
    m_v = opo & MASCARA_VERTICAL
    t = m_v & (meu << 8)
    t |= m_v & (t << 8)
    t |= m_v & (t << 8)
    t |= m_v & (t << 8)
    t |= m_v & (t << 8)
    t |= m_v & (t << 8)
    jogadas |= vazio & (t << 8)

    t = m_v & (meu >> 8)
    t |= m_v & (t >> 8)
    t |= m_v & (t >> 8)
    t |= m_v & (t >> 8)
    t |= m_v & (t >> 8)
    t |= m_v & (t >> 8)
    jogadas |= vazio & (t >> 8)

    # Direções diagonais (SE << 9, SO << 7, NE >> 7, NO >> 9)
    m_d = opo & MASCARA_DIAGONAL
    t = m_d & (meu << 9)
    t |= m_d & (t << 9)
    t |= m_d & (t << 9)
    t |= m_d & (t << 9)
    t |= m_d & (t << 9)
    t |= m_d & (t << 9)
    jogadas |= vazio & (t << 9)

    t = m_d & (meu << 7)
    t |= m_d & (t << 7)
    t |= m_d & (t << 7)
    t |= m_d & (t << 7)
    t |= m_d & (t << 7)
    t |= m_d & (t << 7)
    jogadas |= vazio & (t << 7)

    t = m_d & (meu >> 7)
    t |= m_d & (t >> 7)
    t |= m_d & (t >> 7)
    t |= m_d & (t >> 7)
    t |= m_d & (t >> 7)
    t |= m_d & (t >> 7)
    jogadas |= vazio & (t >> 7)

    t = m_d & (meu >> 9)
    t |= m_d & (t >> 9)
    t |= m_d & (t >> 9)
    t |= m_d & (t >> 9)
    t |= m_d & (t >> 9)
    t |= m_d & (t >> 9)
    jogadas |= vazio & (t >> 9)

    return jogadas


def aplicar_jogada(meu: int, opo: int, bit_jogada: int) -> tuple[int, int]:
    """Aplica `bit_jogada` (1 << idx) para `meu` e retorna (novo_meu, novo_opo)."""
    capturas = 0

    # Horizontais
    m_h = opo & MASCARA_HORIZONTAL
    t = m_h & (bit_jogada << 1)
    if t:
        t |= m_h & (t << 1)
        t |= m_h & (t << 1)
        t |= m_h & (t << 1)
        t |= m_h & (t << 1)
        t |= m_h & (t << 1)
        if (t << 1) & meu:
            capturas |= t

    t = m_h & (bit_jogada >> 1)
    if t:
        t |= m_h & (t >> 1)
        t |= m_h & (t >> 1)
        t |= m_h & (t >> 1)
        t |= m_h & (t >> 1)
        t |= m_h & (t >> 1)
        if (t >> 1) & meu:
            capturas |= t

    # Verticais
    m_v = opo & MASCARA_VERTICAL
    t = m_v & (bit_jogada << 8)
    if t:
        t |= m_v & (t << 8)
        t |= m_v & (t << 8)
        t |= m_v & (t << 8)
        t |= m_v & (t << 8)
        t |= m_v & (t << 8)
        if (t << 8) & meu:
            capturas |= t

    t = m_v & (bit_jogada >> 8)
    if t:
        t |= m_v & (t >> 8)
        t |= m_v & (t >> 8)
        t |= m_v & (t >> 8)
        t |= m_v & (t >> 8)
        t |= m_v & (t >> 8)
        if (t >> 8) & meu:
            capturas |= t

    # Diagonais
    m_d = opo & MASCARA_DIAGONAL
    t = m_d & (bit_jogada << 9)
    if t:
        t |= m_d & (t << 9)
        t |= m_d & (t << 9)
        t |= m_d & (t << 9)
        t |= m_d & (t << 9)
        t |= m_d & (t << 9)
        if (t << 9) & meu:
            capturas |= t

    t = m_d & (bit_jogada << 7)
    if t:
        t |= m_d & (t << 7)
        t |= m_d & (t << 7)
        t |= m_d & (t << 7)
        t |= m_d & (t << 7)
        t |= m_d & (t << 7)
        if (t << 7) & meu:
            capturas |= t

    t = m_d & (bit_jogada >> 7)
    if t:
        t |= m_d & (t >> 7)
        t |= m_d & (t >> 7)
        t |= m_d & (t >> 7)
        t |= m_d & (t >> 7)
        t |= m_d & (t >> 7)
        if (t >> 7) & meu:
            capturas |= t

    t = m_d & (bit_jogada >> 9)
    if t:
        t |= m_d & (t >> 9)
        t |= m_d & (t >> 9)
        t |= m_d & (t >> 9)
        t |= m_d & (t >> 9)
        t |= m_d & (t >> 9)
        if (t >> 9) & meu:
            capturas |= t

    novo_meu = meu | bit_jogada | capturas
    novo_opo = opo ^ capturas
    return novo_meu, novo_opo


def contar_fronteira(pecas: int, vazios: int) -> int:
    """Conta quantas peças de `pecas` são adjacentes a pelo menos uma casa vazia."""
    adj = (
        ((vazios & MASCARA_HORIZONTAL) << 1)
        | ((vazios & MASCARA_HORIZONTAL) >> 1)
        | ((vazios & 0x0101010101010101) << 1)
        | ((vazios & 0x8080808080808080) >> 1)
    )
    adj |= (vazios << 8) & MASCARA_64
    adj |= vazios >> 8
    adj |= ((vazios & 0x7F7F7F7F7F7F7F7F) << 9) & MASCARA_64
    adj |= ((vazios & 0xFEFEFEFEFEFEFEFE) << 7) & MASCARA_64
    adj |= (vazios & 0x7F7F7F7F7F7F7F7F) >> 7
    adj |= (vazios & 0xFEFEFEFEFEFEFEFE) >> 9
    return (pecas & adj).bit_count()


def contar_estaveis_bordas(meu: int) -> int:
    """Estima peças estáveis ancoradas nos cantos ao longo das bordas."""
    estaveis = 0
    # Canto superior esquerdo (0)
    if meu & 1:
        b = 1
        while b <= (1 << 7) and (meu & b):
            estaveis |= b
            b <<= 1
        b = 1
        while b <= (1 << 56) and (meu & b):
            estaveis |= b
            b <<= 8
    # Canto superior direito (7)
    if meu & (1 << 7):
        b = 1 << 7
        while b >= 1 and (meu & b):
            estaveis |= b
            b >>= 1
        b = 1 << 7
        while b <= (1 << 63) and (meu & b):
            estaveis |= b
            b <<= 8
    # Canto inferior esquerdo (56)
    if meu & (1 << 56):
        b = 1 << 56
        while b <= (1 << 63) and (meu & b):
            estaveis |= b
            b <<= 1
        b = 1 << 56
        while b >= 1 and (meu & b):
            estaveis |= b
            b >>= 8
    # Canto inferior direito (63)
    if meu & (1 << 63):
        b = 1 << 63
        while b >= (1 << 56) and (meu & b):
            estaveis |= b
            b >>= 1
        b = 1 << 63
        while b >= (1 << 7) and (meu & b):
            estaveis |= b
            b >>= 8
    return estaveis.bit_count()


# ==============================================================================
# SIMETRIAS DIEDRAIS (8 TRANSFORMAÇÕES DO TABULEIRO 8x8)
# ==============================================================================

def _gerar_tabelas_simetria() -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Pré-computa os 8 mapeamentos de simetria (4 rotações x 2 reflexões) e suas inversas."""
    mapas: list[tuple[int, ...]] = []
    inversos: list[tuple[int, ...]] = []
    for refl in (False, True):
        for rot in range(4):
            mapa = [0] * 64
            inv = [0] * 64
            for r in range(8):
                for c in range(8):
                    nr, nc = r, c
                    if refl:
                        nc = 7 - nc
                    for _ in range(rot):
                        nr, nc = nc, 7 - nr
                    orig = r * 8 + c
                    dest = nr * 8 + nc
                    mapa[orig] = dest
                    inv[dest] = orig
            mapas.append(tuple(mapa))
            inversos.append(tuple(inv))
    return tuple(mapas), tuple(inversos)


SIMETRIAS_INDICE, SIMETRIAS_INVERSA = _gerar_tabelas_simetria()


def transformar_bitboard(bb: int, sym_id: int) -> int:
    """Aplica uma das 8 simetrias (0..7) a um bitboard de 64 bits."""
    if sym_id == 0:
        return bb
    mapa = SIMETRIAS_INDICE[sym_id]
    res = 0
    while bb:
        lsb = bb & -bb
        res |= 1 << mapa[BIT_PARA_INDICE[lsb]]
        bb ^= lsb
    return res


def estado_canonico(meu: int, opo: int) -> tuple[int, int, int]:
    """Retorna a representação canônica (menor tupla sob as 8 simetrias) e o id da simetria."""
    melhor_meu = meu
    melhor_opo = opo
    melhor_sym = 0
    for s in range(1, 8):
        tm = transformar_bitboard(meu, s)
        to = transformar_bitboard(opo, s)
        if (tm, to) < (melhor_meu, melhor_opo):
            melhor_meu, melhor_opo, melhor_sym = tm, to, s
    return melhor_meu, melhor_opo, melhor_sym


def resolver_fim_de_jogo(
    meu: int,
    opo: int,
    alpha: int,
    beta: int,
    passou: bool,
    limite_tempo: float,
    relogio: Any,
    contador: list[int],
    tt_fim: dict[tuple[int, int], tuple[int, int, int]] | None = None,
) -> tuple[int, int, bool]:
    """Solucionador exato de fim de jogo (Alpha-Beta com ordenação Fastest-First).

    Retorna (diferenca_exata_pecas, melhor_bit, tempo_esgotado).
    """
    contador[0] += 1
    if (contador[0] & 255) == 0 and relogio() >= limite_tempo:
        return 0, 0, True

    chave = (meu, opo)
    alpha_orig = alpha
    melhor_tt = 0
    if tt_fim is not None:
        entrada = tt_fim.get(chave)
        if entrada is not None:
            flag, val, melhor_tt = entrada
            if flag == 0:
                return val, melhor_tt, False
            if flag == 1 and val > alpha:
                alpha = val
            elif flag == 2 and val < beta:
                beta = val
            if alpha >= beta:
                return val, melhor_tt, False

    moves = movimentos_legais(meu, opo)
    if moves == 0:
        if passou:
            return meu.bit_count() - opo.bit_count(), 0, False
        val, _, timeout = resolver_fim_de_jogo(
            opo, meu, -beta, -alpha, True, limite_tempo, relogio, contador, tt_fim
        )
        return -val, 0, timeout

    vazios = 64 - (meu | opo).bit_count()
    if vazios == 1:
        # Última casa: calcula pontuação exata imediatamente sem recursão
        nm, no = aplicar_jogada(meu, opo, moves)
        return nm.bit_count() - no.bit_count(), moves, False

    # Ordenação Fastest-First (menos respostas do oponente primeiro) quando há >= 4 vazios
    lista_jogadas: list[tuple[int, int, int, int]] = []
    if vazios >= 4:
        m = moves
        while m:
            lsb = m & -m
            m ^= lsb
            nm, no = aplicar_jogada(meu, opo, lsb)
            # Prioridade: lance da TT -> cantos -> menor mobilidade do oponente
            if lsb == melhor_tt:
                prio = -1000
            else:
                mob_opo = movimentos_legais(no, nm).bit_count()
                canto_bonus = -30 if (lsb & MASCARA_CANTOS) else 0
                prio = mob_opo + canto_bonus
            lista_jogadas.append((prio, lsb, nm, no))
        lista_jogadas.sort(key=lambda x: x[0])
    else:
        m = moves
        while m:
            lsb = m & -m
            m ^= lsb
            nm, no = aplicar_jogada(meu, opo, lsb)
            lista_jogadas.append((0, lsb, nm, no))

    melhor_val = -100
    melhor_bit = lista_jogadas[0][1]

    for _, lsb, nm, no in lista_jogadas:
        val, _, timeout = resolver_fim_de_jogo(
            no, nm, -beta, -alpha, False, limite_tempo, relogio, contador, tt_fim
        )
        if timeout:
            return 0, 0, True
        val = -val
        if val > melhor_val:
            melhor_val = val
            melhor_bit = lsb
        if val > alpha:
            alpha = val
        if alpha >= beta:
            break

    if tt_fim is not None and vazios >= 3:
        if len(tt_fim) > 150000:
            tt_fim.clear()
        if melhor_val <= alpha_orig:
            flag = 2  # Limite superior
        elif melhor_val >= beta:
            flag = 1  # Limite inferior
        else:
            flag = 0  # Valor exato
        tt_fim[chave] = (flag, melhor_val, melhor_bit)

    return melhor_val, melhor_bit, False
