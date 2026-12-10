# ChessAI4F

BitChess is a C++17 UCI chess engine with handcrafted evaluation and NNUE support. This repository contains the engine source, the Fathom tablebase dependency, an NNUE evaluation test runner, and two trained networks.

## Build on Linux

A `Makefile` is provided for portable builds (without `-march=native`):

```bash
make
```

This compiles `bitchess` with `-std=c++17 -O3 -mpopcnt -pthread` and embeds `models/nnue_full_h512.bin` (`EMBED_NNUE=1` by default). To build without embedding the network into the binary, run `make EMBED_NNUE=0`.

## Build on Windows

Use a GCC/G++ toolchain such as Strawberry Perl or MinGW-w64. Include `-static` so the executable runs on machines without MinGW runtime DLLs installed:

```powershell
gcc -O2 -Ithird_party/fathom -c third_party/fathom/tbprobe.c -o tbprobe.o
g++ -std=c++17 -O3 -mpopcnt -DEMBED_NNUE -pthread -static -Ithird_party/fathom -o bitchess.exe main_v091.cpp tbprobe.o
```

Avoid `-march=native` when building binaries intended for other CPUs or automated testing servers.

## Networks

| File | Format | SHA-256 | Notes |
| --- | --- | --- | --- |
| `models/nnue_full_h512.bin` | `LCNNUE01` | `8C8A681E9C137D561FBDA4C28C410C0C2BAC4BA4FCB5578A76226D196350ABE2` | 8 king buckets, 512 hidden units |
| `models/kaggle_v2_nnue768.bin` | `NNUE768` | `63808C72403F7C311B504EFD87E6577999A7DD70F9375D2FD1B89901F9B126A9` | 512 hidden units, 32/32 output layers; experimental |

On startup in UCI mode, BitChess automatically enables NNUE by searching for `models/nnue_full_h512.bin`, `nnue_full_h512.bin`, or `nnue.bin` (next to the executable or in the working directory), and falls back to the embedded `models/nnue_full_h512.bin` network when compiled with `-DEMBED_NNUE`.

Both formats are also supported by the engine's `EvalFile` option. To select a different network in a UCI GUI, set `EvalFile` to its path and leave `UseNNUE` enabled. For example:

```text
setoption name EvalFile value models/nnue_full_h512.bin
setoption name UseNNUE value true
```

For an equal-weight ensemble of two `LCNNUE01` networks, set `EvalFile` and `EvalFile2`. The engine averages their centipawn evaluations at each search node; this costs extra evaluation time and is disabled by default.

```text
setoption name EvalFile value path/to/nnue_h768.bin
setoption name EvalFile2 value path/to/nnue_h512.bin
```

Clear the second network with `setoption name EvalFile2 value <empty>`.

For the command-line evaluator in PowerShell:

```powershell
$env:EVALFILE = ".\models\nnue_full_h512.bin"
.\bitchess.exe nnue-eval "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

`nnue-eval` reports the pure network evaluation in centipawns from the side-to-move perspective; it does not run search.

## Evaluation test

The test runner compares the engine's pure NNUE evaluations with expected centipawn values:

```powershell
python .\nnue_eval_test.py --engine .\bitchess.exe --self-test
python .\nnue_eval_test.py --engine .\bitchess.exe --network .\models\nnue_full_h512.bin --cases .\eval_cases.txt --tolerance 2
```

Each non-comment line in `eval_cases.txt` must have the form `FEN | expected_cp`. The self-test creates a temporary synthetic `LCNNUE01` network and checks it against the Python reference evaluator.

## Licensing

The BitChess source code and NNUE weights in this repository are licensed under the [MIT License](LICENSE). The Fathom files retain their separate MIT terms in `third_party/fathom/LICENSE`.
