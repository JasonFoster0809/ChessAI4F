# BitChess 1.0 (ChessAI4F)

**BitChess** is a C++17 UCI chess engine featuring SIMD-accelerated NNUE evaluation (`LCNNUE01` / `LCNNUE02`), Fathom Syzygy tablebase probing, Lazy SMP search, and SPSA-tuned heuristics.

- **Lichess Bot:** [@ChessAI4F](https://lichess.org/@/ChessAI4F) (Bullet ~2758 · Blitz ~2789 · Rapid ~2824)
- **BitChess Web (WASM):** [BitChess Web App](https://donguyenduykhang010-bitchess-web.static.hf.space/) — Game Review, Personal Puzzles, Player Style Radar, Live Lichess TV, Play vs BitChess, and Analysis Board.

## Highlights

- **NNUE Evaluation (`LCNNUE01` & `LCNNUE02`):**
  - Supports 16 king-bucket horizontal-mirror architectures (`king16h1024.bin`, `768×16hm → 1024×2 SCReLU → 1×8 output buckets`) as well as `8×768` and `8×512` networks.
  - Supports experimental `LCNNUE02` threat-input networks.
  - Optional dual-network ensemble (`EvalFile` + `EvalFile2`).
- **Search:**
  - PVS, Aspiration Windows, LMR, LMP, Futility/History/SEE Pruning, Null Move Pruning with Zugzwang verification, Singular Extensions, ProbCut, QSearch stalemate detection, and Lazy SMP multi-threading.
  - Tuned via 35-parameter SPSA and Profile-Guided Optimization (PGO).
- **Personality & UCI Options:**
  - `SkillLevel` / `UCI_LimitStrength` / `UCI_Elo`
  - `Aggression`, `MoreComplex`, `RapidAttack`, `EvalScale`
  - `SyzygyPath` (via Fathom)

## Build on Linux

A `Makefile` is provided for portable builds (without `-march=native`):

```bash
make
```

This compiles `bitchess` with `-std=c++17 -O3 -mpopcnt -pthread` and embeds `models/nnue_v4_h768.bin` (`EMBED_NNUE=1` by default). To build without embedding the network into the binary, run `make EMBED_NNUE=0`.

## Build on Windows

Use a GCC/G++ toolchain such as MSYS2 MinGW-w64 or Strawberry Perl. Include `-static` so the executable runs on machines without MinGW runtime DLLs installed:

```powershell
gcc -O2 -Ithird_party/fathom -c third_party/fathom/tbprobe.c -o tbprobe.o
g++ -std=c++17 -O3 -mpopcnt -DEMBED_NNUE -pthread -static -Ithird_party/fathom -o bitchess.exe main_v091.cpp tbprobe.o
```

Avoid `-march=native` when building binaries intended for other CPUs or automated testing servers.

## Networks

| File | Format | Notes |
| --- | --- | --- |
| `models/king16h1024.bin` | `LCNNUE01` | 16 king buckets (horizontal mirror), 1024 hidden units — live network |
| `models/nnue_v4_h768.bin` | `LCNNUE01` | 8 king buckets, 768 hidden units — embedded default in `Makefile` |
| `models/nnue_v3_h768.bin` | `LCNNUE01` | 8 king buckets, 768 hidden units |
| `models/nnue_full_h512.bin` | `LCNNUE01` | 8 king buckets, 512 hidden units |
| `models/kaggle_v2_nnue768.bin` | `NNUE768` | 512 hidden units, 32/32 output layers; experimental |

On startup in UCI mode, BitChess automatically loads the external network configured via `EvalFile` (or searches standard paths next to the executable / working directory) and falls back to the embedded network when compiled with `-DEMBED_NNUE`.

```text
setoption name EvalFile value models/king16h1024.bin
setoption name UseNNUE value true
```

For an equal-weight ensemble of two `LCNNUE01` networks, set both `EvalFile` and `EvalFile2` (disabled by default; clear with `setoption name EvalFile2 value <empty>`).

For the command-line evaluator in PowerShell:

```powershell
$env:EVALFILE = ".\models\king16h1024.bin"
.\bitchess.exe nnue-eval "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

`nnue-eval` reports the pure network evaluation in centipawns from the side-to-move perspective; it does not run search.

## Evaluation Test

The test runner compares the engine's pure NNUE evaluations with expected centipawn values:

```powershell
python .\nnue_eval_test.py --engine .\bitchess.exe --self-test
python .\nnue_eval_test.py --engine .\bitchess.exe --network .\models\king16h1024.bin --cases .\eval_cases.txt --tolerance 2
```

Each non-comment line in `eval_cases.txt` must have the form `FEN | expected_cp`. The self-test creates a temporary synthetic `LCNNUE01` network and checks it against the Python reference evaluator.

## Licensing

The BitChess source code and NNUE weights in this repository are licensed under the [MIT License](LICENSE). The Fathom files retain their separate MIT terms in `third_party/fathom/LICENSE`.
