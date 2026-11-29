/*
 * Motor nativo em C de alto desempenho para o agente Bellminator (Othello).
 *
 * Características:
 * - Zero dependências externas (compilado com -nostdlib -ffreestanding):
 *   funciona em qualquer sistema Linux x86_64 sem problemas de versão da glibc.
 * - Bitboards de 64 bits (Kogge-Stone) para geração e aplicação de jogadas.
 * - Avaliador exato da Rede N-Tuple Simétrica de 10 estágios (34 padrões + globais).
 * - Busca Negamax PVS com Aprofundamento Iterativo, Tabela de Transposição,
 *   Killer Moves e Heurística de Histórico.
 * - Solucionador exato de fim de jogo com ordenação Fastest-First e TT exata.
 */

#include <stdint.h>

#define MASCARA_H      0x7E7E7E7E7E7E7E7EULL
#define MASCARA_V      0x00FFFFFFFFFFFF00ULL
#define MASCARA_D      0x007E7E7E7E7E7E00ULL
#define MASCARA_CANTOS 0x8100000000000081ULL

#define MULT_DIAG      0x0101010101010101ULL
#define DIAG_PRINC     0x8040201008040201ULL
#define DIAG_ANTI      0x0102040810204080ULL
#define DIAG7_UR       0x0080402010080402ULL
#define DIAG7_LL       0x4020100804020100ULL
#define DIAG7_UL       0x0001020408102040ULL
#define DIAG7_LR       0x0204081020408000ULL

/* Offsets exatos em `rede_ntuple.py` */
#define NUM_ESTAGIOS        10
#define OFF_BORDA_2X        0
#define OFF_CANTO_2X5       59049
#define OFF_CANTO_3X3       118098
#define OFF_LINHA_2         137781
#define OFF_LINHA_3         144342
#define OFF_LINHA_4         150903
#define OFF_DIAG_8          157464
#define OFF_DIAG_7          164025
#define OFF_GLOBAIS         166212
#define TOTAL_PESOS_ESTAGIO 166217

/* Offsets dentro do buffer unificado `tabelas_b2t` (464 int32) */
#define TB_OFF_B2T8     0
#define TB_OFF_B2T7     256
#define TB_OFF_B2T5     384
#define TB_OFF_B2T5_REV 416
#define TB_OFF_B2T3     448
#define TB_OFF_B2T3_REV 456

#define MAX_PLY 64

/* Pesos posicionais estáticos para ordenação rápida de jogadas */
static const int16_t PRIO_CASA[64] = {
    120, -25,  20,   5,   5,  20, -25, 120,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
     20,  -5,  15,   3,   3,  15,  -5,  20,
      5,  -5,   3,   3,   3,   3,  -5,   5,
      5,  -5,   3,   3,   3,   3,  -5,   5,
     20,  -5,  15,   3,   3,  15,  -5,  20,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
    120, -25,  20,   5,   5,  20, -25, 120
};

/* Entrada da Tabela de Transposição do meio de jogo (24 bytes, sem colisões) */
typedef struct {
    uint64_t meu;
    uint64_t opo;
    float valor;
    int8_t prof;
    uint8_t flag;        /* 0=exato, 1=limite inferior, 2=limite superior */
    uint8_t melhor_casa; /* 0..63, ou 255 se indefinida */
    uint8_t idade;
} EntradaTT;

/* Entrada da Tabela de Transposição do solucionador exato (24 bytes, sem colisões) */
typedef struct {
    uint64_t meu;
    uint64_t opo;
    int8_t valor;
    uint8_t flag;
    uint8_t melhor_casa;
    uint8_t valido;
    uint32_t pad;
} EntradaFimTT;

typedef int32_t (*FuncChecarTempo)(void);

typedef struct {
    const float *pesos;
    const int32_t *b2t8;
    const int32_t *b2t7;
    const int32_t *b2t5;
    const int32_t *b2t5_rev;
    const int32_t *b2t3;
    const int32_t *b2t3_rev;
    EntradaTT *tt;
    uint32_t tt_mask;
    uint8_t idade_tt;
    int64_t nos;
    int64_t orcamento_nos;
    int32_t abortado;
    FuncChecarTempo checar_tempo;
    uint8_t killers[MAX_PLY][2];
    int32_t historia[64];
} ContextoBusca;

typedef struct {
    EntradaFimTT *tt;
    uint32_t tt_mask;
    int64_t nos;
    int64_t orcamento_nos;
    int32_t abortado;
    FuncChecarTempo checar_tempo;
} ContextoFim;

static inline uint64_t misturar_hash(uint64_t meu, uint64_t opo) {
    uint64_t h = meu ^ (opo * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

static inline uint64_t transpor_bb_c(uint64_t x) {
    uint64_t t;
    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
    return x ^ t ^ (t << 28);
}

uint64_t movimentos_legais_c(uint64_t meu, uint64_t opo) {
    uint64_t vazio = ~(meu | opo);
    uint64_t jogadas = 0ULL;
    uint64_t m_h = opo & MASCARA_H;
    uint64_t m_v = opo & MASCARA_V;
    uint64_t m_d = opo & MASCARA_D;
    uint64_t t;

    t = m_h & (meu << 1);  t |= m_h & (t << 1); t |= m_h & (t << 1);
    t |= m_h & (t << 1);   t |= m_h & (t << 1); t |= m_h & (t << 1);
    jogadas |= vazio & (t << 1);

    t = m_h & (meu >> 1);  t |= m_h & (t >> 1); t |= m_h & (t >> 1);
    t |= m_h & (t >> 1);   t |= m_h & (t >> 1); t |= m_h & (t >> 1);
    jogadas |= vazio & (t >> 1);

    t = m_v & (meu << 8);  t |= m_v & (t << 8); t |= m_v & (t << 8);
    t |= m_v & (t << 8);   t |= m_v & (t << 8); t |= m_v & (t << 8);
    jogadas |= vazio & (t << 8);

    t = m_v & (meu >> 8);  t |= m_v & (t >> 8); t |= m_v & (t >> 8);
    t |= m_v & (t >> 8);   t |= m_v & (t >> 8); t |= m_v & (t >> 8);
    jogadas |= vazio & (t >> 8);

    t = m_d & (meu << 9);  t |= m_d & (t << 9); t |= m_d & (t << 9);
    t |= m_d & (t << 9);   t |= m_d & (t << 9); t |= m_d & (t << 9);
    jogadas |= vazio & (t << 9);

    t = m_d & (meu << 7);  t |= m_d & (t << 7); t |= m_d & (t << 7);
    t |= m_d & (t << 7);   t |= m_d & (t << 7); t |= m_d & (t << 7);
    jogadas |= vazio & (t << 7);

    t = m_d & (meu >> 7);  t |= m_d & (t >> 7); t |= m_d & (t >> 7);
    t |= m_d & (t >> 7);   t |= m_d & (t >> 7); t |= m_d & (t >> 7);
    jogadas |= vazio & (t >> 7);

    t = m_d & (meu >> 9);  t |= m_d & (t >> 9); t |= m_d & (t >> 9);
    t |= m_d & (t >> 9);   t |= m_d & (t >> 9); t |= m_d & (t >> 9);
    jogadas |= vazio & (t >> 9);

    return jogadas;
}

static inline void aplicar_jogada_c(
    uint64_t meu, uint64_t opo, uint64_t bit_jogada,
    uint64_t *novo_meu, uint64_t *novo_opo
) {
    uint64_t capturas = 0ULL;
    uint64_t m_h = opo & MASCARA_H;
    uint64_t m_v = opo & MASCARA_V;
    uint64_t m_d = opo & MASCARA_D;
    uint64_t t;

    t = m_h & (bit_jogada << 1);
    if (t) { t |= m_h & (t << 1); t |= m_h & (t << 1); t |= m_h & (t << 1); t |= m_h & (t << 1); t |= m_h & (t << 1); if ((t << 1) & meu) capturas |= t; }
    t = m_h & (bit_jogada >> 1);
    if (t) { t |= m_h & (t >> 1); t |= m_h & (t >> 1); t |= m_h & (t >> 1); t |= m_h & (t >> 1); t |= m_h & (t >> 1); if ((t >> 1) & meu) capturas |= t; }

    t = m_v & (bit_jogada << 8);
    if (t) { t |= m_v & (t << 8); t |= m_v & (t << 8); t |= m_v & (t << 8); t |= m_v & (t << 8); t |= m_v & (t << 8); if ((t << 8) & meu) capturas |= t; }
    t = m_v & (bit_jogada >> 8);
    if (t) { t |= m_v & (t >> 8); t |= m_v & (t >> 8); t |= m_v & (t >> 8); t |= m_v & (t >> 8); t |= m_v & (t >> 8); if ((t >> 8) & meu) capturas |= t; }

    t = m_d & (bit_jogada << 9);
    if (t) { t |= m_d & (t << 9); t |= m_d & (t << 9); t |= m_d & (t << 9); t |= m_d & (t << 9); t |= m_d & (t << 9); if ((t << 9) & meu) capturas |= t; }
    t = m_d & (bit_jogada << 7);
    if (t) { t |= m_d & (t << 7); t |= m_d & (t << 7); t |= m_d & (t << 7); t |= m_d & (t << 7); t |= m_d & (t << 7); if ((t << 7) & meu) capturas |= t; }
    t = m_d & (bit_jogada >> 7);
    if (t) { t |= m_d & (t >> 7); t |= m_d & (t >> 7); t |= m_d & (t >> 7); t |= m_d & (t >> 7); t |= m_d & (t >> 7); if ((t >> 7) & meu) capturas |= t; }
    t = m_d & (bit_jogada >> 9);
    if (t) { t |= m_d & (t >> 9); t |= m_d & (t >> 9); t |= m_d & (t >> 9); t |= m_d & (t >> 9); t |= m_d & (t >> 9); if ((t >> 9) & meu) capturas |= t; }

    *novo_meu = meu | bit_jogada | capturas;
    *novo_opo = opo ^ capturas;
}

static inline int32_t contar_fronteira_c(uint64_t pecas, uint64_t vazios) {
    uint64_t adj = ((vazios & MASCARA_H) << 1)
                 | ((vazios & MASCARA_H) >> 1)
                 | ((vazios & 0x0101010101010101ULL) << 1)
                 | ((vazios & 0x8080808080808080ULL) >> 1);
    adj |= (vazios << 8);
    adj |= (vazios >> 8);
    adj |= ((vazios & 0x7F7F7F7F7F7F7F7FULL) << 9);
    adj |= ((vazios & 0xFEFEFEFEFEFEFEFEULL) << 7);
    adj |= ((vazios & 0x7F7F7F7F7F7F7F7FULL) >> 7);
    adj |= ((vazios & 0xFEFEFEFEFEFEFEFEULL) >> 9);
    return __builtin_popcountll(pecas & adj);
}

static inline int32_t contar_estaveis_bordas_c(uint64_t meu) {
    uint64_t est = 0ULL;
    if (meu & 1ULL) {
        for (int c = 0; c < 8 && (meu & (1ULL << c)); c++) est |= (1ULL << c);
        for (int r = 0; r < 8 && (meu & (1ULL << (r * 8))); r++) est |= (1ULL << (r * 8));
    }
    if (meu & (1ULL << 7)) {
        for (int c = 7; c >= 0 && (meu & (1ULL << c)); c--) est |= (1ULL << c);
        for (int r = 0; r < 8 && (meu & (1ULL << (r * 8 + 7))); r++) est |= (1ULL << (r * 8 + 7));
    }
    if (meu & (1ULL << 56)) {
        for (int c = 0; c < 8 && (meu & (1ULL << (56 + c))); c++) est |= (1ULL << (56 + c));
        for (int r = 7; r >= 0 && (meu & (1ULL << (r * 8))); r--) est |= (1ULL << (r * 8));
    }
    if (meu & (1ULL << 63)) {
        for (int c = 7; c >= 0 && (meu & (1ULL << (56 + c))); c--) est |= (1ULL << (56 + c));
        for (int r = 7; r >= 0 && (meu & (1ULL << (r * 8 + 7))); r--) est |= (1ULL << (r * 8 + 7));
    }
    return __builtin_popcountll(est);
}

static inline float avaliar_interno_c(
    uint64_t meu, uint64_t opo,
    const float *pesos,
    const int32_t *b2t8, const int32_t *b2t7,
    const int32_t *b2t5, const int32_t *b2t5_rev,
    const int32_t *b2t3, const int32_t *b2t3_rev
) {
    int32_t total = __builtin_popcountll(meu | opo);
    int32_t est = (total - 4) / 6;
    if (est < 0) est = 0;
    if (est >= NUM_ESTAGIOS) est = NUM_ESTAGIOS - 1;

    const float *row = pesos + (est * TOTAL_PESOS_ESTAGIO);
    const float *tb = row + OFF_BORDA_2X;
    const float *tk2 = row + OFF_CANTO_2X5;
    const float *tc = row + OFF_CANTO_3X3;
    const float *tl2 = row + OFF_LINHA_2;
    const float *tl3 = row + OFF_LINHA_3;
    const float *tl4 = row + OFF_LINHA_4;
    const float *td8 = row + OFF_DIAG_8;
    const float *td7 = row + OFF_DIAG_7;
    const float *wg = row + OFF_GLOBAIS;

    uint64_t mt = transpor_bb_c(meu);
    uint64_t ot = transpor_bb_c(opo);

    float soma = 0.0f;

    /* 4 bordas + 2 casas X */
    soma += tb[b2t8[meu & 0xFF] + 2 * b2t8[opo & 0xFF]
        + 6561 * (((int32_t)((meu >> 9) & 1ULL)) + 2 * ((int32_t)((opo >> 9) & 1ULL)))
        + 19683 * (((int32_t)((meu >> 14) & 1ULL)) + 2 * ((int32_t)((opo >> 14) & 1ULL)))];
    soma += tb[b2t8[(meu >> 56) & 0xFF] + 2 * b2t8[(opo >> 56) & 0xFF]
        + 6561 * (((int32_t)((meu >> 49) & 1ULL)) + 2 * ((int32_t)((opo >> 49) & 1ULL)))
        + 19683 * (((int32_t)((meu >> 54) & 1ULL)) + 2 * ((int32_t)((opo >> 54) & 1ULL)))];
    soma += tb[b2t8[mt & 0xFF] + 2 * b2t8[ot & 0xFF]
        + 6561 * (((int32_t)((mt >> 9) & 1ULL)) + 2 * ((int32_t)((ot >> 9) & 1ULL)))
        + 19683 * (((int32_t)((mt >> 14) & 1ULL)) + 2 * ((int32_t)((ot >> 14) & 1ULL)))];
    soma += tb[b2t8[(mt >> 56) & 0xFF] + 2 * b2t8[(ot >> 56) & 0xFF]
        + 6561 * (((int32_t)((mt >> 49) & 1ULL)) + 2 * ((int32_t)((ot >> 49) & 1ULL)))
        + 19683 * (((int32_t)((mt >> 54) & 1ULL)) + 2 * ((int32_t)((ot >> 54) & 1ULL)))];

    /* 8 cantos 2x5 */
    soma += tk2[(b2t5[meu & 31] + 2 * b2t5[opo & 31]) + 243 * (b2t5[(meu >> 8) & 31] + 2 * b2t5[(opo >> 8) & 31])];
    soma += tk2[(b2t5_rev[(meu >> 3) & 31] + 2 * b2t5_rev[(opo >> 3) & 31]) + 243 * (b2t5_rev[(meu >> 11) & 31] + 2 * b2t5_rev[(opo >> 11) & 31])];
    soma += tk2[(b2t5[(meu >> 56) & 31] + 2 * b2t5[(opo >> 56) & 31]) + 243 * (b2t5[(meu >> 48) & 31] + 2 * b2t5[(opo >> 48) & 31])];
    soma += tk2[(b2t5_rev[(meu >> 59) & 31] + 2 * b2t5_rev[(opo >> 59) & 31]) + 243 * (b2t5_rev[(meu >> 51) & 31] + 2 * b2t5_rev[(opo >> 51) & 31])];

    soma += tk2[(b2t5[mt & 31] + 2 * b2t5[ot & 31]) + 243 * (b2t5[(mt >> 8) & 31] + 2 * b2t5[(ot >> 8) & 31])];
    soma += tk2[(b2t5_rev[(mt >> 3) & 31] + 2 * b2t5_rev[(ot >> 3) & 31]) + 243 * (b2t5_rev[(mt >> 11) & 31] + 2 * b2t5_rev[(ot >> 11) & 31])];
    soma += tk2[(b2t5[(mt >> 56) & 31] + 2 * b2t5[(ot >> 56) & 31]) + 243 * (b2t5[(mt >> 48) & 31] + 2 * b2t5[(ot >> 48) & 31])];
    soma += tk2[(b2t5_rev[(mt >> 59) & 31] + 2 * b2t5_rev[(ot >> 59) & 31]) + 243 * (b2t5_rev[(mt >> 51) & 31] + 2 * b2t5_rev[(ot >> 51) & 31])];

    /* 4 cantos 3x3 */
    soma += tc[(b2t3[meu & 7] + 2 * b2t3[opo & 7]) + 27 * (b2t3[(meu >> 8) & 7] + 2 * b2t3[(opo >> 8) & 7]) + 729 * (b2t3[(meu >> 16) & 7] + 2 * b2t3[(opo >> 16) & 7])];
    soma += tc[(b2t3_rev[(meu >> 5) & 7] + 2 * b2t3_rev[(opo >> 5) & 7]) + 27 * (b2t3_rev[(meu >> 13) & 7] + 2 * b2t3_rev[(opo >> 13) & 7]) + 729 * (b2t3_rev[(meu >> 21) & 7] + 2 * b2t3_rev[(opo >> 21) & 7])];
    soma += tc[(b2t3[(meu >> 56) & 7] + 2 * b2t3[(opo >> 56) & 7]) + 27 * (b2t3[(meu >> 48) & 7] + 2 * b2t3[(opo >> 48) & 7]) + 729 * (b2t3[(meu >> 40) & 7] + 2 * b2t3[(opo >> 40) & 7])];
    soma += tc[(b2t3_rev[(meu >> 61) & 7] + 2 * b2t3_rev[(opo >> 61) & 7]) + 27 * (b2t3_rev[(meu >> 53) & 7] + 2 * b2t3_rev[(opo >> 53) & 7]) + 729 * (b2t3_rev[(meu >> 45) & 7] + 2 * b2t3_rev[(opo >> 45) & 7])];

    /* Linhas e colunas 2, 3, 4 */
    soma += tl2[b2t8[(meu >> 8) & 0xFF] + 2 * b2t8[(opo >> 8) & 0xFF]];
    soma += tl2[b2t8[(meu >> 48) & 0xFF] + 2 * b2t8[(opo >> 48) & 0xFF]];
    soma += tl2[b2t8[(mt >> 8) & 0xFF] + 2 * b2t8[(ot >> 8) & 0xFF]];
    soma += tl2[b2t8[(mt >> 48) & 0xFF] + 2 * b2t8[(ot >> 48) & 0xFF]];

    soma += tl3[b2t8[(meu >> 16) & 0xFF] + 2 * b2t8[(opo >> 16) & 0xFF]];
    soma += tl3[b2t8[(meu >> 40) & 0xFF] + 2 * b2t8[(opo >> 40) & 0xFF]];
    soma += tl3[b2t8[(mt >> 16) & 0xFF] + 2 * b2t8[(ot >> 16) & 0xFF]];
    soma += tl3[b2t8[(mt >> 40) & 0xFF] + 2 * b2t8[(ot >> 40) & 0xFF]];

    soma += tl4[b2t8[(meu >> 24) & 0xFF] + 2 * b2t8[(opo >> 24) & 0xFF]];
    soma += tl4[b2t8[(meu >> 32) & 0xFF] + 2 * b2t8[(opo >> 32) & 0xFF]];
    soma += tl4[b2t8[(mt >> 24) & 0xFF] + 2 * b2t8[(ot >> 24) & 0xFF]];
    soma += tl4[b2t8[(mt >> 32) & 0xFF] + 2 * b2t8[(ot >> 32) & 0xFF]];

    /* 2 diagonais de 8 casas */
    soma += td8[b2t8[((meu & DIAG_PRINC) * MULT_DIAG) >> 56] + 2 * b2t8[((opo & DIAG_PRINC) * MULT_DIAG) >> 56]];
    soma += td8[b2t8[((meu & DIAG_ANTI) * MULT_DIAG) >> 56] + 2 * b2t8[((opo & DIAG_ANTI) * MULT_DIAG) >> 56]];

    /* 4 diagonais de 7 casas */
    soma += td7[b2t7[((meu & DIAG7_UR) * MULT_DIAG) >> 57] + 2 * b2t7[((opo & DIAG7_UR) * MULT_DIAG) >> 57]];
    soma += td7[b2t7[((meu & DIAG7_LL) * MULT_DIAG) >> 56] + 2 * b2t7[((opo & DIAG7_LL) * MULT_DIAG) >> 56]];
    soma += td7[b2t7[((meu & DIAG7_UL) * MULT_DIAG) >> 56] + 2 * b2t7[((opo & DIAG7_UL) * MULT_DIAG) >> 56]];
    soma += td7[b2t7[((meu & DIAG7_LR) * MULT_DIAG) >> 57] + 2 * b2t7[((opo & DIAG7_LR) * MULT_DIAG) >> 57]];

    /* 4 características globais aprendidas + viés */
    int32_t mob_m = __builtin_popcountll(movimentos_legais_c(meu, opo));
    int32_t mob_o = __builtin_popcountll(movimentos_legais_c(opo, meu));
    float mob = (float)(mob_m - mob_o) / (float)(mob_m + mob_o + 2);

    int32_t est_m = contar_estaveis_bordas_c(meu);
    int32_t est_o = contar_estaveis_bordas_c(opo);
    float est_v = (float)(est_m - est_o) / 16.0f;

    uint64_t vaz_bb = ~(meu | opo);
    int32_t fr_m = contar_fronteira_c(meu, vaz_bb);
    int32_t fr_o = contar_fronteira_c(opo, vaz_bb);
    float front = (float)(fr_o - fr_m) / (float)(fr_m + fr_o + 2);

    float par = (__builtin_popcountll(vaz_bb) & 1) ? 1.0f : -1.0f;

    soma += wg[0] * mob + wg[1] * est_v + wg[2] * front + wg[3] * par + wg[4];
    return soma;
}

float avaliar_ntuple_c(uint64_t meu, uint64_t opo, const float *pesos, const int32_t *tabelas_b2t) {
    return avaliar_interno_c(
        meu, opo, pesos,
        tabelas_b2t + TB_OFF_B2T8,
        tabelas_b2t + TB_OFF_B2T7,
        tabelas_b2t + TB_OFF_B2T5,
        tabelas_b2t + TB_OFF_B2T5_REV,
        tabelas_b2t + TB_OFF_B2T3,
        tabelas_b2t + TB_OFF_B2T3_REV
    );
}

/* Ordena as jogadas legais por TT -> Killers -> Histórico -> Posição / 1-ply */
static int32_t gerar_e_ordenar_jogadas(
    ContextoBusca *ctx,
    uint64_t meu, uint64_t opo, uint64_t moves,
    int32_t prof, int32_t ply, uint8_t melhor_tt,
    uint8_t *casas_out, uint64_t *nm_out, uint64_t *no_out
) {
    int32_t scores[32];
    int32_t n = 0;
    uint8_t k0 = (ply < MAX_PLY) ? ctx->killers[ply][0] : 255;
    uint8_t k1 = (ply < MAX_PLY) ? ctx->killers[ply][1] : 255;

    uint64_t m = moves;
    while (m) {
        uint8_t casa = (uint8_t)__builtin_ctzll(m);
        uint64_t bit = 1ULL << casa;
        m ^= bit;

        uint64_t nm, no;
        aplicar_jogada_c(meu, opo, bit, &nm, &no);
        casas_out[n] = casa;
        nm_out[n] = nm;
        no_out[n] = no;

        int32_t sc;
        if (casa == melhor_tt) {
            sc = 100000000;
        } else if (bit & MASCARA_CANTOS) {
            sc = 50000000 + PRIO_CASA[casa];
        } else if (casa == k0) {
            sc = 30000000;
        } else if (casa == k1) {
            sc = 20000000;
        } else if (prof >= 4) {
            /* Ordenação rasa pela própria rede N-Tuple nos nós superiores */
            float ev = -avaliar_interno_c(
                no, nm, ctx->pesos,
                ctx->b2t8, ctx->b2t7, ctx->b2t5, ctx->b2t5_rev, ctx->b2t3, ctx->b2t3_rev
            );
            sc = (int32_t)(ev * 1000.0f) + (ctx->historia[casa] >> 4);
        } else {
            sc = (int32_t)PRIO_CASA[casa] * 16 + ctx->historia[casa];
        }
        scores[n] = sc;
        n++;
    }

    /* Insertion sort (extremamente rápido para n <= 20) */
    for (int32_t i = 1; i < n; i++) {
        int32_t sc_i = scores[i];
        uint8_t c_i = casas_out[i];
        uint64_t nm_i = nm_out[i];
        uint64_t no_i = no_out[i];
        int32_t j = i - 1;
        while (j >= 0 && scores[j] < sc_i) {
            scores[j + 1] = scores[j];
            casas_out[j + 1] = casas_out[j];
            nm_out[j + 1] = nm_out[j];
            no_out[j + 1] = no_out[j];
            j--;
        }
        scores[j + 1] = sc_i;
        casas_out[j + 1] = c_i;
        nm_out[j + 1] = nm_i;
        no_out[j + 1] = no_i;
    }
    return n;
}

static float negamax_pvs_c(
    ContextoBusca *ctx,
    uint64_t meu, uint64_t opo,
    int32_t prof, int32_t ply,
    float alpha, float beta, int32_t passou,
    uint8_t *melhor_casa_out
) {
    ctx->nos++;
    if (ctx->nos >= ctx->orcamento_nos) {
        ctx->abortado = 1;
        return 0.0f;
    }
    if ((ctx->nos & 2047LL) == 0 && ctx->checar_tempo != (FuncChecarTempo)0) {
        if (ctx->checar_tempo()) {
            ctx->abortado = 1;
            return 0.0f;
        }
    }

    uint64_t chave = misturar_hash(meu, opo);
    EntradaTT *ent = &ctx->tt[chave & ctx->tt_mask];
    float alpha_orig = alpha;
    uint8_t melhor_tt = 255;

    if (ent->meu == meu && ent->opo == opo) {
        melhor_tt = ent->melhor_casa;
        if (ply > 0 && (int32_t)ent->prof >= prof) {
            if (ent->flag == 0) {
                if (melhor_casa_out) *melhor_casa_out = melhor_tt;
                return ent->valor;
            }
            if (ent->flag == 1 && ent->valor > alpha) alpha = ent->valor;
            else if (ent->flag == 2 && ent->valor < beta) beta = ent->valor;
            if (alpha >= beta) {
                if (melhor_casa_out) *melhor_casa_out = melhor_tt;
                return ent->valor;
            }
        }
    }

    if (prof <= 0) {
        return avaliar_interno_c(
            meu, opo, ctx->pesos,
            ctx->b2t8, ctx->b2t7, ctx->b2t5, ctx->b2t5_rev, ctx->b2t3, ctx->b2t3_rev
        );
    }

    uint64_t moves = movimentos_legais_c(meu, opo);
    if (moves == 0ULL) {
        if (passou) {
            int32_t diff = __builtin_popcountll(meu) - __builtin_popcountll(opo);
            if (diff > 0) return 500.0f + (float)diff;
            if (diff < 0) return -500.0f + (float)diff;
            return 0.0f;
        }
        return -negamax_pvs_c(ctx, opo, meu, prof, ply + 1, -beta, -alpha, 1, (uint8_t *)0);
    }

    if (melhor_tt < 64 && (((1ULL << melhor_tt) & moves) == 0ULL)) {
        melhor_tt = 255;
    }

    uint8_t casas[32];
    uint64_t nms[32];
    uint64_t nos_arr[32];
    int32_t n = gerar_e_ordenar_jogadas(
        ctx, meu, opo, moves, prof, ply, melhor_tt, casas, nms, nos_arr
    );

    float melhor_val = -1e9f;
    uint8_t melhor_casa = casas[0];

    for (int32_t i = 0; i < n; i++) {
        float val;
        if (i == 0) {
            val = -negamax_pvs_c(ctx, nos_arr[i], nms[i], prof - 1, ply + 1, -beta, -alpha, 0, (uint8_t *)0);
        } else {
            val = -negamax_pvs_c(ctx, nos_arr[i], nms[i], prof - 1, ply + 1, -alpha - 1e-4f, -alpha, 0, (uint8_t *)0);
            if (!ctx->abortado && val > alpha && val < beta) {
                val = -negamax_pvs_c(ctx, nos_arr[i], nms[i], prof - 1, ply + 1, -beta, -alpha, 0, (uint8_t *)0);
            }
        }
        if (ctx->abortado) return 0.0f;

        if (val > melhor_val) {
            melhor_val = val;
            melhor_casa = casas[i];
        }
        if (val > alpha) {
            alpha = val;
        }
        if (alpha >= beta) {
            if (ply < MAX_PLY && casas[i] != ctx->killers[ply][0]) {
                ctx->killers[ply][1] = ctx->killers[ply][0];
                ctx->killers[ply][0] = casas[i];
            }
            ctx->historia[casas[i]] += prof * prof;
            break;
        }
    }

    /* Atualiza Tabela de Transposição com prioridade para profundidade/idade */
    if ((ent->meu | ent->opo) == 0ULL || ent->idade != ctx->idade_tt || prof >= (int32_t)ent->prof) {
        ent->meu = meu;
        ent->opo = opo;
        ent->valor = melhor_val;
        ent->prof = (int8_t)prof;
        ent->flag = (melhor_val <= alpha_orig) ? 2 : ((melhor_val >= beta) ? 1 : 0);
        ent->melhor_casa = melhor_casa;
        ent->idade = ctx->idade_tt;
    }

    if (melhor_casa_out) *melhor_casa_out = melhor_casa;
    return melhor_val;
}

int32_t buscar_melhor_jogada_c(
    uint64_t meu, uint64_t opo,
    int32_t prof_max, int64_t orcamento_nos,
    const float *pesos, const int32_t *tabelas_b2t,
    void *tt_buf, uint32_t tt_mask, uint8_t idade_tt,
    float *valor_saida, int64_t *nos_executados, int32_t *prof_alcancada,
    FuncChecarTempo checar_tempo
) {
    uint64_t moves = movimentos_legais_c(meu, opo);
    if (moves == 0ULL) {
        *valor_saida = 0.0f;
        *nos_executados = 0;
        *prof_alcancada = 0;
        return -1;
    }

    /* Resposta instantânea se houver apenas uma jogada legal */
    if ((moves & (moves - 1ULL)) == 0ULL) {
        *valor_saida = 0.0f;
        *nos_executados = 1;
        *prof_alcancada = 1;
        return (int32_t)__builtin_ctzll(moves);
    }

    ContextoBusca ctx;
    ctx.pesos = pesos;
    ctx.b2t8 = tabelas_b2t + TB_OFF_B2T8;
    ctx.b2t7 = tabelas_b2t + TB_OFF_B2T7;
    ctx.b2t5 = tabelas_b2t + TB_OFF_B2T5;
    ctx.b2t5_rev = tabelas_b2t + TB_OFF_B2T5_REV;
    ctx.b2t3 = tabelas_b2t + TB_OFF_B2T3;
    ctx.b2t3_rev = tabelas_b2t + TB_OFF_B2T3_REV;
    ctx.tt = (EntradaTT *)tt_buf;
    ctx.tt_mask = tt_mask;
    ctx.idade_tt = idade_tt;
    ctx.nos = 0;
    ctx.orcamento_nos = orcamento_nos;
    ctx.abortado = 0;
    ctx.checar_tempo = checar_tempo;

    for (int32_t i = 0; i < MAX_PLY; i++) {
        ctx.killers[i][0] = 255;
        ctx.killers[i][1] = 255;
    }
    for (int32_t i = 0; i < 64; i++) {
        ctx.historia[i] = 0;
    }

    int32_t vazios = 64 - __builtin_popcountll(meu | opo);
    if (prof_max > vazios) prof_max = vazios;

    uint8_t melhor_global = (uint8_t)__builtin_ctzll(moves);
    float valor_global = 0.0f;
    int32_t prof_ok = 0;

    for (int32_t prof = 1; prof <= prof_max; prof++) {
        uint8_t melhor_prof = melhor_global;
        float val = negamax_pvs_c(
            &ctx, meu, opo, prof, 0, -1e9f, 1e9f, 0, &melhor_prof
        );
        if (ctx.abortado) {
            break;
        }
        melhor_global = melhor_prof;
        valor_global = val;
        prof_ok = prof;
        if (checar_tempo == (FuncChecarTempo)0 && ctx.nos * 2 >= orcamento_nos) {
            /* Evita iniciar nova profundidade sem folga quando guiado só por nós */
            if (prof >= 4) break;
        }
        if (checar_tempo != (FuncChecarTempo)0 && checar_tempo()) {
            break;
        }
    }

    if (melhor_global >= 64 || (((moves >> melhor_global) & 1ULL) == 0ULL)) {
        melhor_global = (uint8_t)__builtin_ctzll(moves);
    }

    *valor_saida = valor_global;
    *nos_executados = ctx.nos;
    *prof_alcancada = prof_ok;
    return (int32_t)melhor_global;
}

/* ============================================================================
 * SOLUCIONADOR EXATO DE FIM DE JOGO EM C (FASTEST-FIRST + TT SEM COLISÕES)
 * ============================================================================ */

static int32_t resolver_fim_recursivo(
    ContextoFim *ctx,
    uint64_t meu, uint64_t opo,
    int32_t alpha, int32_t beta, int32_t passou,
    uint8_t *melhor_casa_out
) {
    ctx->nos++;
    if ((ctx->nos & 2047LL) == 0) {
        if (ctx->nos >= ctx->orcamento_nos) {
            ctx->abortado = 1;
            return 0;
        }
        if (ctx->checar_tempo != (FuncChecarTempo)0 && ctx->checar_tempo()) {
            ctx->abortado = 1;
            return 0;
        }
    }

    int32_t vazios = 64 - __builtin_popcountll(meu | opo);
    int32_t alpha_orig = alpha;
    uint8_t melhor_tt = 255;
    EntradaFimTT *ent = (EntradaFimTT *)0;

    if (vazios >= 5 && ctx->tt != (EntradaFimTT *)0) {
        uint64_t h = misturar_hash(meu, opo);
        ent = &ctx->tt[h & ctx->tt_mask];
        if (ent->valido && ent->meu == meu && ent->opo == opo) {
            melhor_tt = ent->melhor_casa;
            int32_t v = (int32_t)ent->valor;
            if (ent->flag == 0) {
                if (melhor_casa_out) *melhor_casa_out = melhor_tt;
                return v;
            }
            if (ent->flag == 1 && v > alpha) alpha = v;
            else if (ent->flag == 2 && v < beta) beta = v;
            if (alpha >= beta) {
                if (melhor_casa_out) *melhor_casa_out = melhor_tt;
                return v;
            }
        }
    }

    uint64_t moves = movimentos_legais_c(meu, opo);
    if (moves == 0ULL) {
        if (passou) {
            return __builtin_popcountll(meu) - __builtin_popcountll(opo);
        }
        return -resolver_fim_recursivo(ctx, opo, meu, -beta, -alpha, 1, (uint8_t *)0);
    }

    if (vazios == 1) {
        uint64_t nm, no;
        aplicar_jogada_c(meu, opo, moves, &nm, &no);
        if (melhor_casa_out) *melhor_casa_out = (uint8_t)__builtin_ctzll(moves);
        return __builtin_popcountll(nm) - __builtin_popcountll(no);
    }

    uint8_t casas[24];
    uint64_t nms[24];
    uint64_t nos_arr[24];
    int32_t prios[24];
    int32_t n = 0;

    uint64_t m = moves;
    while (m) {
        uint8_t casa = (uint8_t)__builtin_ctzll(m);
        uint64_t bit = 1ULL << casa;
        m ^= bit;
        uint64_t nm, no;
        aplicar_jogada_c(meu, opo, bit, &nm, &no);
        casas[n] = casa;
        nms[n] = nm;
        nos_arr[n] = no;

        if (vazios >= 4) {
            if (casa == melhor_tt) {
                prios[n] = -10000;
            } else {
                int32_t mob_opo = __builtin_popcountll(movimentos_legais_c(no, nm));
                int32_t canto = (bit & MASCARA_CANTOS) ? -25 : 0;
                prios[n] = mob_opo + canto;
            }
        } else {
            prios[n] = 0;
        }
        n++;
    }

    if (vazios >= 4 && n > 1) {
        for (int32_t i = 1; i < n; i++) {
            int32_t p_i = prios[i];
            uint8_t c_i = casas[i];
            uint64_t nm_i = nms[i];
            uint64_t no_i = nos_arr[i];
            int32_t j = i - 1;
            while (j >= 0 && prios[j] > p_i) {
                prios[j + 1] = prios[j];
                casas[j + 1] = casas[j];
                nms[j + 1] = nms[j];
                nos_arr[j + 1] = nos_arr[j];
                j--;
            }
            prios[j + 1] = p_i;
            casas[j + 1] = c_i;
            nms[j + 1] = nm_i;
            nos_arr[j + 1] = no_i;
        }
    }

    int32_t melhor_val = -100;
    uint8_t melhor_casa = casas[0];

    for (int32_t i = 0; i < n; i++) {
        int32_t val = -resolver_fim_recursivo(
            ctx, nos_arr[i], nms[i], -beta, -alpha, 0, (uint8_t *)0
        );
        if (ctx->abortado) return 0;

        if (val > melhor_val) {
            melhor_val = val;
            melhor_casa = casas[i];
        }
        if (val > alpha) alpha = val;
        if (alpha >= beta) break;
    }

    if (ent != (EntradaFimTT *)0) {
        ent->meu = meu;
        ent->opo = opo;
        ent->valor = (int8_t)melhor_val;
        ent->flag = (melhor_val <= alpha_orig) ? 2 : ((melhor_val >= beta) ? 1 : 0);
        ent->melhor_casa = melhor_casa;
        ent->valido = 1;
    }

    if (melhor_casa_out) *melhor_casa_out = melhor_casa;
    return melhor_val;
}

int32_t resolver_fim_exato_c(
    uint64_t meu, uint64_t opo,
    int32_t alpha, int32_t beta,
    int64_t orcamento_nos,
    void *tt_fim_buf, uint32_t tt_fim_mask,
    int32_t *placar_saida, int64_t *nos_executados, int32_t *abortado,
    FuncChecarTempo checar_tempo
) {
    uint64_t moves = movimentos_legais_c(meu, opo);
    if (moves == 0ULL) {
        *placar_saida = 0;
        *nos_executados = 0;
        *abortado = 0;
        return -1;
    }

    ContextoFim ctx;
    ctx.tt = (EntradaFimTT *)tt_fim_buf;
    ctx.tt_mask = tt_fim_mask;
    ctx.nos = 0;
    ctx.orcamento_nos = orcamento_nos;
    ctx.abortado = 0;
    ctx.checar_tempo = checar_tempo;

    uint8_t melhor_casa = (uint8_t)__builtin_ctzll(moves);
    int32_t placar = resolver_fim_recursivo(
        &ctx, meu, opo, alpha, beta, 0, &melhor_casa
    );

    if (melhor_casa >= 64 || (((moves >> melhor_casa) & 1ULL) == 0ULL)) {
        melhor_casa = (uint8_t)__builtin_ctzll(moves);
    }

    *placar_saida = placar;
    *nos_executados = ctx.nos;
    *abortado = ctx.abortado;
    return (int32_t)melhor_casa;
}
