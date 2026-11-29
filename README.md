# Othello Bellminator

A high-performance Reinforcement Learning Othello AI built for the **PMR3541 (Reinforcement Learning in Robotics)** competition at **USP (Escola Politécnica)**.

Designed to operate strictly within the competition's hard real-time constraints (**150 ms/move**, **1000 ms** initialization, **< 100 MB** self-contained package, no external processes or network calls), **Bellminator v2** combines a zero-dependency native C bitboard search engine with a 10-stage symmetric N-Tuple network trained via $\text{TD}(\lambda)$ and tournament log distillation.

---

## Architecture (`Bellminator/`)

1. **Freestanding 64-Bit Bitboard C Engine (`motor_nativo.c` / `motor_nativo.so`)**
   - Compiled with `-O3 -mpopcnt -nostdlib -ffreestanding` (**35 KB**, zero external glibc dependencies) with automatic pure-Python fallback (`motor_bitboard.py`).
   - Kogge-Stone parallel move generation and capture application, achieving **~3.64M nodes/s** (Depth 8–10 in midgame).
   - Real-time wall-clock callback (`FuncChecarTempo`) checked every 2,048 nodes against an **86 ms** budget (64 ms safety margin below the 150 ms hard limit).

2. **10-Stage Symmetric N-Tuple Network (`rede_ntuple.py`)**
   - Evaluates **34 pattern instances** across 8 pattern families (`borda_2x`, `canto_2x5`, `canto_3x3`, `linha_2..4`, `diag_8`, `diag_7`) + 4 learned global features (mobility, edge stability, frontier discs, parity) across 10 game stages.
   - Enforces exact 8-fold dihedral symmetry ($D_4$) during both inference and $\text{TD}(\lambda)$ updates.

3. **PVS Alpha-Beta Search & Exact Endgame Solver (`jogador.py`)**
   - Iterative Deepening Principal Variation Search (PVS) with a 24-byte collision-free Transposition Table, Killer Moves, and History Heuristic.
   - **Exact Endgame Solver** with Fastest-First move ordering: full `[-64, +64]` exact disc-differential solve at $\le 14$ empty squares, and Win/Loss/Draw `[-1, +1]` proof + margin refinement at $15\text{--}18$ empty squares.

4. **Deep Opening Book & Match Adaptation (`livro_aberturas.npz`)**
   - Pre-computed Depth 9–11 canonical opening book (380 positions) paired with per-opponent outcome tracking in `informa_fim()` to adapt across 100-game matches.

---

## Verified Benchmarks

Measured through `proxies.py` (`JogadorProxy`) with real `150 ms` hard thread timeouts:

- **Timing Audit (`test_runner.py --auditar-tempo`)**:
  - `cria_jogador()`: **35.5 ms** (limit: 1000 ms)
  - `escolhe_jogada()`: **53.8 ms** avg / **86.8 ms** max (limit: 150 ms)
  - Technical defeats / timeouts: **0**

- **Head-to-Head Results (100 Verification Games)**:

| Matchup | Games | W – D – L | Disc Differential | Tech Losses |
|---|---:|---:|---:|---:|
| `Bellminator v2` vs `bot_heuristic` (Bitboard PVS + exact endgame) | 40 | **40 – 0 – 0** | **+1,696** | 0 |
| `Bellminator v2` vs `Bellminator v1` (6-stage Python N-Tuple) | 20 | **20 – 0 – 0** | **+457** | 0 |
| `Bellminator v2` vs `bot_rita_clone` (log-based opponent) | 20 | **20 – 0 – 0** | **+520** | 0 |
| `Bellminator v2` vs `bot_jupiter_clone` (log-based opponent) | 20 | **20 – 0 – 0** | **+502** | 0 |

---

## Project Structure

```text
othello-bellminator/
├── Bellminator/              # Self-contained submission package (~964 KB)
│   ├── __init__.py
│   ├── jogador.py            # Main agent (cria_jogador & BellminatorPlayer)
│   ├── motor_bitboard.py     # 64-bit bitboard primitives & Python fallback
│   ├── motor_c_wrapper.py    # ctypes bindings to motor_nativo.so
│   ├── motor_nativo.c        # Freestanding C search & endgame solver
│   ├── motor_nativo.so       # Pre-compiled zero-dependency shared library
│   ├── rede_ntuple.py        # 10-stage symmetric N-Tuple network
│   ├── pesos_ntuple.npz      # Trained RL weights
│   └── livro_aberturas.npz   # Pre-computed canonical opening book
├── bots/                     # Modular sparring & experimental AI bots
│   ├── bot_heuristic.py      # Classical Othello heuristic + Bitboard PVS
│   ├── bot_dqn.py            # NumPy MLP afterstate-value DQN + online TD
│   ├── bot_alphazero_v1.py   # Dual Policy+Value network + PUCT MCTS
│   ├── bot_yuuki_pg.py       # Conv2D Policy Gradient (REINFORCE)
│   ├── bot_random.py         # Uniform random baseline
│   └── bot_*_clone.py        # Empirical clones built from tournament logs
├── othello.py                # Official game environment
├── proxies.py                # Official timeout proxy & match runner (compara_ais)
├── test_runner.py            # Match, round-robin tournament & timing audit CLI
├── treinar_super_bot.py      # Log distillation + deep C self-play trainer
├── treinar_bots.py           # Local trainers for N-Tuple, DQN & AlphaZero
└── treinar_colab.py          # Google Colab GPU/TPU & post-round training script
```

---

## Usage

### Run Matches, Tournaments & Timing Audits

```bash
# Audit strict competition time limits for all bots
python test_runner.py --auditar-tempo

# Run a head-to-head match (even number of games)
python test_runner.py --bot1 Bellminator.jogador --bot2 bots.bot_heuristic --partidas 20

# Run a full round-robin tournament
python test_runner.py --torneio --partidas 10
```

### Training

```bash
# Train Bellminator v2 (log distillation + deep C self-play + opening book)
python treinar_super_bot.py --minutos 15 --epocas-logs 4 --prof 4

# Recompile native C engine if modifying motor_nativo.c
gcc -O3 -mpopcnt -fPIC -shared -nostdlib -ffreestanding -fno-builtin \
    -fno-tree-loop-distribute-patterns -fno-stack-protector \
    Bellminator/motor_nativo.c -o Bellminator/motor_nativo.so
```
