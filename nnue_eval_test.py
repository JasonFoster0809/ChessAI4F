#!/usr/bin/env python3
"""Compare pure NNUE CLI evaluations against expected centipawn scores."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile


QA, QB, SCALE = 255, 64, 400
KING_BUCKETS = [
    0, 1, 2, 3, 4, 4, 5, 5,
    6, 6, 7, 7, 6, 6, 7, 7,
    6, 6, 7, 7, 6, 6, 7, 7,
    6, 6, 7, 7, 6, 6, 7, 7,
]
PIECE_TYPES = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}
SELF_TEST_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/ppp2ppp/2n1bn2/3pp3/3PP3/2N1BN2/PPP2PPP/R3K2R b KQkq - 4 8",
    "4k3/8/2p5/3p4/3P4/2P5/8/4K3 w - - 0 1",
]


def trunc_div(numerator, denominator):
    return numerator // denominator if numerator >= 0 else -((-numerator) // denominator)


def reference_eval(fen, h, w1, b1, out_w, out_bias):
    fields = fen.split()
    ranks = fields[0].split("/")
    pieces = []
    for row, rank in enumerate(ranks):
        file_index = 0
        for token in rank:
            if token.isdigit():
                file_index += int(token)
                continue
            square = (7 - row) * 8 + file_index
            color = 0 if token.isupper() else 1
            pieces.append((color, PIECE_TYPES[token.lower()], square))
            file_index += 1

    stm = 0 if fields[1] == "w" else 1
    accs = []
    for perspective in range(2):
        king_square = next(sq for color, piece, sq in pieces
                           if color == perspective and piece == PIECE_TYPES["k"])
        if perspective == 1:
            king_square ^= 56
        mirror_files = king_square % 8 >= 4
        if mirror_files:
            king_square ^= 7
        king_bucket = KING_BUCKETS[(king_square // 8) * 4 + king_square % 8]
        acc = list(b1)
        for color, piece, square in pieces:
            if perspective == 1:
                square ^= 56
            if mirror_files:
                square ^= 7
            relative_piece = (0 if color == perspective else 6) + piece
            feature = king_bucket * 768 + relative_piece * 64 + square
            row = feature * h
            for i in range(h):
                acc[i] += w1[row + i]
        accs.append(acc)

    output_bucket = min(7, max(0, (len(pieces) - 2) // 4))
    weight_base = output_bucket * 2 * h
    total = 0
    for i in range(h):
        us = min(QA, max(0, accs[stm][i]))
        them = min(QA, max(0, accs[stm ^ 1][i]))
        total += us * us * out_w[weight_base + i]
        total += them * them * out_w[weight_base + h + i]
    value = trunc_div(total, QA) + out_bias[output_bucket]
    return trunc_div(value * SCALE, QA * QB)


def write_self_test_network(path):
    hidden = 4
    w1 = [((index * 7 + index // 13) % 17) - 8
          for index in range(8 * 768 * hidden)]
    b1 = [-25, 7, 19, 255]
    out_w = [((index * 5 + 3) % 31) - 15 for index in range(8 * 2 * hidden)]
    out_bias = [-1100, -700, -300, 100, 300, 700, 1100, 1700]
    with open(path, "wb") as stream:
        stream.write(b"LCNNUE01")
        stream.write(struct.pack("<6i", 8, hidden, 8, QA, QB, SCALE))
        stream.write(struct.pack("<" + "h" * len(w1), *w1))
        stream.write(struct.pack("<" + "h" * len(b1), *b1))
        stream.write(struct.pack("<" + "h" * len(out_w), *out_w))
        stream.write(struct.pack("<8i", *out_bias))
    return hidden, w1, b1, out_w, out_bias


def read_cases(path):
    cases = []
    with open(path, encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fen, separator, expected = line.rpartition("|")
            if not separator:
                raise ValueError(f"{path}:{line_number}: expected FEN | expected_cp")
            try:
                cases.append((fen.strip(), int(expected.strip()), line_number))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: expected_cp must be an integer") from exc
    if not cases:
        raise ValueError(f"{path}: no test positions found")
    return cases


def run_cases(engine, network, cases, tolerance):
    env = os.environ.copy()
    env["EVALFILE"] = str(Path(network).resolve())
    failures = []
    for fen, expected, label in cases:
        result = subprocess.run(
            [str(Path(engine).resolve()), "nnue-eval", fen],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=30,
        )
        if result.returncode:
            raise RuntimeError(f"{label}: engine failed ({result.returncode}): {result.stderr.strip()}")
        try:
            actual = int(result.stdout.strip())
        except ValueError as exc:
            raise RuntimeError(f"{label}: expected one integer from engine, got {result.stdout!r}") from exc
        delta = abs(actual - expected)
        print(f"{label}: expected={expected} actual={actual} delta={delta}")
        if delta > tolerance:
            failures.append((label, expected, actual, delta))
    if failures:
        details = "; ".join(
            f"{label}: expected {expected}, got {actual} (delta {delta})"
            for label, expected, actual, delta in failures
        )
        raise AssertionError(f"{len(failures)}/{len(cases)} evaluations exceed tolerance {tolerance}: {details}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, help="BitChess executable built from main_v091.cpp")
    parser.add_argument("--network", help="LCNNUE01 network; required unless --self-test is used")
    parser.add_argument("--cases", help="UTF-8 text file with one `FEN | expected_cp` row per position")
    parser.add_argument("--tolerance", type=int, default=2)
    parser.add_argument("--self-test", action="store_true", help="exercise the loader and pure eval using a generated network")
    args = parser.parse_args()
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")
    if args.self_test and args.cases:
        parser.error("--self-test and --cases are separate test modes")
    if not args.self_test and (not args.network or not args.cases):
        parser.error("--network and --cases are required unless --self-test is used")

    if args.self_test:
        with tempfile.TemporaryDirectory() as temp:
            network = Path(temp) / "synthetic.nnue"
            h, w1, b1, out_w, out_bias = write_self_test_network(network)
            cases = [
                (fen, reference_eval(fen, h, w1, b1, out_w, out_bias), index)
                for index, fen in enumerate(SELF_TEST_FENS, 1)
            ]
            run_cases(args.engine, network, cases, 0)
    else:
        run_cases(args.engine, args.network, read_cases(args.cases), args.tolerance)


if __name__ == "__main__":
    main()
