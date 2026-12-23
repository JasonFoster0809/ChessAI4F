// BitChess 0.9: bitboards + magic bitboards + legal movegen + alpha-beta search + NNUE + UCI (threaded).
// Square index: a1 = 0, b1 = 1, ... h1 = 7, a2 = 8, ... h8 = 63.
// Build:  gcc -O2 -Ithird_party/fathom -c third_party/fathom/tbprobe.c -o tbprobe.o
//         g++ -std=c++17 -O3 -march=native -pthread -Ithird_party/fathom -o bitchess main.cpp tbprobe.o
//         (C++17 is required: std::filesystem and over-aligned heap allocation for the 64-byte aligned accumulators.
//          Add -DNNUE_CHECK to verify every incremental accumulator against a from-scratch rebuild.)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <random>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "third_party/fathom/tbprobe.h"

using U64 = uint64_t;
std::mutex g_syzygyMutex;
std::string g_syzygyPath;
unsigned g_syzygyLargest = 0;
bool g_syzygyHasDtz = false;
int g_syzygyProbeLimit = 7;
std::atomic<uint64_t> g_syzygyCacheGen{0};

enum Color { WHITE, BLACK };
enum Piece { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE };
enum Flags { F_CAPTURE = 1, F_DOUBLE = 2, F_EP = 4, F_CASTLE = 8 };
enum Castling { WK = 1, WQ = 2, BK = 4, BQ = 8 };

constexpr U64 FILE_A = 0x0101010101010101ULL, FILE_H = FILE_A << 7;

inline U64 bit(int sq) { return 1ULL << sq; }
inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int popLsb(U64& b) { int s = lsb(b); b &= b - 1; return s; }

// ---------- Output (the search runs in its own thread, so serialize printing) ----------
std::mutex outMutex;
void emit(const std::string& s) {
    std::lock_guard<std::mutex> g(outMutex);
    std::cout << s << std::endl;
}

// ---------- Attack tables ----------
U64 knightAtt[64], kingAtt[64], pawnAtt[2][64];
U64 bishopEmptyAtt[64], rookEmptyAtt[64];
U64 fileMask[8], adjFileMask[8], passedMask[2][64], shieldMask[2][64];
U64 lineBB[64][64], betweenBB[64][64];
bool g_chess960 = false;
int lmrTable[64][64];
int g_rfpMult = 181, g_rfpImp = 146, g_fpBase = 60, g_fpImp = 174, g_fpNoImp = 101;
int g_razorMult = 270, g_nmpDiv = 309, g_probCutMargin = 159;
int g_lmrBase = 173, g_lmrDiv = 247, g_aspDelta = 6;
// Extended 24 tunable search parameters (35-param SPSA iter 1068 Avg-25)
int g_razorBase = 121, g_rfpTtPv = 47, g_nmpBase = 3, g_qsDelta = 379;
int g_lmpBaseImp = 10, g_lmpBaseNoImp = 5, g_fpHistDiv = 25, g_histPruneMult = 2622;
int g_quietSeeMult = 54, g_capSeeMult = 159, g_capSeeHistDiv = 56;
int g_seMargin = 141, g_seDblMargin = 50;
int g_lmrHistDiv = 5, g_lmrCutNode = 628, g_lmrTtPv = 396;
int g_lmrNoImp = 489, g_lmrKiller = 269, g_lmrTtCap = 838;
int g_histMult = 34, g_histMax = 1276, g_corrClamp = 202, g_corrDiv = 56;
int g_capHistOrdDiv = 56;
void initLmrTable() {
    const double base = g_lmrBase / 100.0;
    const double div = std::max(0.5, g_lmrDiv / 100.0);
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++)
            lmrTable[d][m] = (int)((base + std::log((double)d) * std::log((double)m) / div) * 1024.0);
}
U64 zPiece[2][6][64], zCastle[16], zEp[8], zSide;

U64 rngState = 0x9E3779B97F4A7C15ULL;
U64 rnd() {  // splitmix64
    U64 z = (rngState += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Slow ray-walking sliders: used only to build the magic tables (and as the reference).
U64 slowSlide(int sq, U64 occ, const int dr[4], const int df[4]) {
    U64 a = 0;
    int r = sq / 8, f = sq % 8;
    for (int d = 0; d < 4; d++) {
        int rr = r + dr[d], ff = f + df[d];
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            U64 b = bit(rr * 8 + ff);
            a |= b;
            if (occ & b) break;
            rr += dr[d];
            ff += df[d];
        }
    }
    return a;
}
U64 slowRook(int sq, U64 occ) {
    static const int dr[4] = {1, -1, 0, 0}, df[4] = {0, 0, 1, -1};
    return slowSlide(sq, occ, dr, df);
}
U64 slowBishop(int sq, U64 occ) {
    static const int dr[4] = {1, 1, -1, -1}, df[4] = {1, -1, 1, -1};
    return slowSlide(sq, occ, dr, df);
}

// ---------- Magic bitboards (magics are found at startup, takes a few ms) ----------
struct Magic { U64 mask, magic; U64* att; int shift; };
Magic rookMagic[64], bishopMagic[64];
U64 rookTable[102400], bishopTable[5248];

inline U64 rookAtt(int sq, U64 occ) {
    const Magic& m = rookMagic[sq];
    return m.att[((occ & m.mask) * m.magic) >> m.shift];
}
inline U64 bishopAtt(int sq, U64 occ) {
    const Magic& m = bishopMagic[sq];
    return m.att[((occ & m.mask) * m.magic) >> m.shift];
}

void initMagics(bool rook) {
    Magic* M = rook ? rookMagic : bishopMagic;
    U64* table = rook ? rookTable : bishopTable;
    U64 state = 0x2545F4914F6CDD1DULL;  // xorshift64*, independent from the zobrist RNG
    auto next = [&]() {
        state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
        return state * 0x2545F4914F6CDD1DULL;
    };
    std::vector<U64> occs(4096), refs(4096), tab(4096);
    std::vector<int> stamp(4096);
    int offset = 0;
    for (int sq = 0; sq < 64; sq++) {
        int r = sq / 8, f = sq % 8;
        U64 edges = ((0xFFULL | (0xFFULL << 56)) & ~(0xFFULL << (8 * r))) | ((FILE_A | FILE_H) & ~(FILE_A << f));
        U64 mask = (rook ? slowRook(sq, 0) : slowBishop(sq, 0)) & ~edges;
        int bits = popcount(mask), size = 1 << bits, n = 0;
        U64 sub = 0;
        do {  // enumerate every blocker subset (carry-rippler)
            occs[n] = sub;
            refs[n] = rook ? slowRook(sq, sub) : slowBishop(sq, sub);
            n++;
            sub = (sub - mask) & mask;
        } while (sub);
        Magic& m = M[sq];
        m.mask = mask; m.shift = 64 - bits; m.att = table + offset;
        std::fill(stamp.begin(), stamp.begin() + size, 0);
        for (int attempt = 1;; attempt++) {
            U64 magic = next() & next() & next();
            if (popcount((mask * magic) >> 56) < 6) continue;
            bool ok = true;
            for (int i = 0; i < n && ok; i++) {
                int idx = (int)((occs[i] * magic) >> m.shift);
                if (stamp[idx] != attempt) { stamp[idx] = attempt; tab[idx] = refs[i]; }
                else if (tab[idx] != refs[i]) ok = false;
            }
            if (!ok) continue;
            m.magic = magic;
            for (int i = 0; i < n; i++) m.att[(occs[i] * magic) >> m.shift] = refs[i];
            break;
        }
        offset += size;
    }
}

void initTables() {
    const int kn[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
    const int kg[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (int f = 0; f < 8; f++) {
        fileMask[f] = FILE_A << f;
        adjFileMask[f] = (f > 0 ? FILE_A << (f - 1) : 0) | (f < 7 ? FILE_A << (f + 1) : 0);
    }
    for (int sq = 0; sq < 64; sq++) {
        int r = sq / 8, f = sq % 8;
        knightAtt[sq] = kingAtt[sq] = pawnAtt[0][sq] = pawnAtt[1][sq] = 0;
        for (auto& d : kn) {
            int rr = r + d[0], ff = f + d[1];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) knightAtt[sq] |= bit(rr * 8 + ff);
        }
        for (auto& d : kg) {
            int rr = r + d[0], ff = f + d[1];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) kingAtt[sq] |= bit(rr * 8 + ff);
        }
        for (int df : {-1, 1}) {
            int ff = f + df;
            if (ff < 0 || ff > 7) continue;
            if (r < 7) pawnAtt[WHITE][sq] |= bit((r + 1) * 8 + ff);
            if (r > 0) pawnAtt[BLACK][sq] |= bit((r - 1) * 8 + ff);
        }
        // Passed-pawn mask (files f-1..f+1, all ranks in front) and king pawn-shield mask (next two ranks).
        passedMask[WHITE][sq] = passedMask[BLACK][sq] = shieldMask[WHITE][sq] = shieldMask[BLACK][sq] = 0;
        for (int rr = 0; rr < 8; rr++)
            for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ff++) {
                U64 b = bit(rr * 8 + ff);
                if (rr > r) passedMask[WHITE][sq] |= b;
                if (rr < r) passedMask[BLACK][sq] |= b;
                if (rr == r + 1 || rr == r + 2) shieldMask[WHITE][sq] |= b;
                if (rr == r - 1 || rr == r - 2) shieldMask[BLACK][sq] |= b;
            }
    }
    initMagics(true);
    initMagics(false);
    for (int sq = 0; sq < 64; sq++) {
        bishopEmptyAtt[sq] = bishopAtt(sq, 0);
        rookEmptyAtt[sq] = rookAtt(sq, 0);
    }
    for (int s1 = 0; s1 < 64; s1++) {
        for (int s2 = 0; s2 < 64; s2++) {
            lineBB[s1][s2] = betweenBB[s1][s2] = 0;
            if (s1 == s2) continue;
            if (rookAtt(s1, 0) & bit(s2)) {
                lineBB[s1][s2] = (rookAtt(s1, 0) & rookAtt(s2, 0)) | bit(s1) | bit(s2);
                betweenBB[s1][s2] = rookAtt(s1, bit(s2)) & rookAtt(s2, bit(s1));
            } else if (bishopAtt(s1, 0) & bit(s2)) {
                lineBB[s1][s2] = (bishopAtt(s1, 0) & bishopAtt(s2, 0)) | bit(s1) | bit(s2);
                betweenBB[s1][s2] = bishopAtt(s1, bit(s2)) & bishopAtt(s2, bit(s1));
            }
        }
    }
    for (int c = 0; c < 2; c++) for (int p = 0; p < 6; p++) for (int q = 0; q < 64; q++) zPiece[c][p][q] = rnd();
    for (auto& k : zCastle) k = rnd();
    for (auto& k : zEp) k = rnd();
    zSide = rnd();
    initLmrTable();
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    extern bool g_hasAVX2;
    g_hasAVX2 = __builtin_cpu_supports("avx2");
#endif
}
bool g_hasAVX2 = false;

inline U64 pawnAttacksBB(int c, U64 p) {
    return c == WHITE ? (((p << 7) & ~FILE_H) | ((p << 9) & ~FILE_A))
                      : (((p >> 9) & ~FILE_H) | ((p >> 7) & ~FILE_A));
}

// ---------- Move ----------
struct Move {
    uint8_t from = 0, to = 0, promo = 0, flags = 0;  // promo: piece type, 0 = none
};

struct MoveList {
    Move m[256];
    int n = 0;
    void add(int f, int t, int fl = 0, int pr = 0) {
        m[n].from = f; m[n].to = t; m[n].flags = fl; m[n].promo = pr;
        n++;
    }
};

std::string moveStr(const Move& m) {
    int to = m.to;
    if ((m.flags & F_CASTLE) && !g_chess960) {
        const int base = m.from & 56;
        to = base + (m.to > m.from ? 6 : 2);
    }
    std::string s;
    s += char('a' + m.from % 8); s += char('1' + m.from / 8);
    s += char('a' + to % 8);     s += char('1' + to / 8);
    if (m.promo) s += "?nbrqk"[m.promo];  // index 1..5 -> n b r q k
    return s;
}

// ---------- NNUE weights (loader + evaluation further below) ----------
constexpr int NN_MAXH = 1024; // maximum hidden size (supports H=512, H=768, H=1024 LCNNUE01 networks)
constexpr int NN_QA = 255;    // fixed by the file format: the loader rejects anything else, so loops can use the constant

// 64-byte aligned storage for the weights so that every row of w1 starts on a cache line when h is a multiple of 32.
template <class T>
struct AlignedAlloc {
    using value_type = T;
    AlignedAlloc() = default;
    template <class U> AlignedAlloc(const AlignedAlloc<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    template <class U> bool operator==(const AlignedAlloc<U>&) const { return true; }
    template <class U> bool operator!=(const AlignedAlloc<U>&) const { return false; }
};
template <class T> using AlignedVec = std::vector<T, AlignedAlloc<T>>;

struct NNUE {
    int version = 1;  // 1 = CReLU: clamp(x, 0, qa);  2 = SCReLU: clamp(x, 0, qa)^2 / qa
    int h = 0, qa = NN_QA, qb = 64, scale = 400;
    AlignedVec<int16_t> w1, b1, w2;  // w1[feature * h + i]
    int32_t b2 = 0;
};
NNUE g_nnue;
constexpr int NN_MAX_BUCKETS = 16;
constexpr int NN_OUTPUT_BUCKETS = 8;
struct BucketedNNUE {
    int kingBuckets = 8;
    int threatInputs = 0;
    int h = 0, qa = NN_QA, qb = 64, scale = 400;
    bool int16Safe = false;
    uint8_t simdOutMode[NN_OUTPUT_BUCKETS] = {};
    AlignedVec<int16_t> w1, wThreat, b1, outW;
    std::vector<int32_t> outBias;
    int64_t outWideBias[NN_OUTPUT_BUCKETS] = {};
};
BucketedNNUE g_bucketedNNUE;
bool g_useBucketedNNUE = false;
BucketedNNUE g_bucketedNNUE2;
bool g_useBucketedNNUE2 = false;
std::string g_nnueInfo2 = "NNUE2 not loaded (single-network evaluation)";
struct NNUE768 {
    int h = 512, l1 = 32, l2 = 32, qa = NN_QA, qb = 64, scale = 400;
    std::vector<int16_t> ftW, ftB;
    std::vector<int8_t> l1W, l2W, outW;
    std::vector<int32_t> l1B, l2B;
    int32_t outB = 0;
};
NNUE768 g_nnue768;
bool g_useNNUE768 = false;
struct HKP64NNUE {
    int h = 256, l1 = 32, l2 = 32, qa = 1024, qb1 = 1024, qb2 = 1024, qo = 1024, scale = 240;
    AlignedVec<int16_t> ftW, ftB, l1W, l2W;
    std::vector<int32_t> l1B, l2B, outW;
    int32_t outB = 0;
};
HKP64NNUE g_hkp64;
bool g_useHKP64 = false;
int g_hkpMatAnchor = 100;
int g_evalScale = 187;  // 0 = use network header scale (400); >0 overrides bucketed NNUE eval scale (100..800)
bool g_useNNUE = false;
uint32_t g_nnGen = 1;  // bumped whenever the net changes or is toggled: invalidates accumulators already built
std::string g_nnueInfo = "NNUE not loaded (using handcrafted eval)";

// ---------- Board ----------
struct CastleInfo {
    uint8_t mask[64];
    int8_t rook[2][2] = {{7, 0}, {63, 56}};
    int8_t king[2] = {4, 60};
    CastleInfo() { std::fill(mask, mask + 64, (uint8_t)15); }
};
CastleInfo g_castle;

struct Board {
    U64 pc[2][6] = {};
    U64 occ[2] = {};
    U64 all = 0;
    uint8_t mb[64];  // piece type on each square (NO_PIECE if empty)
    int stm = WHITE, castling = 0, ep = -1, half = 0, full = 1;
    U64 key = 0;  // Zobrist hash
    U64 pawnKey = 0;
    U64 minorKey = 0;
    U64 nonPawnKey[2] = {0, 0};

    Board() {
        std::fill(mb, mb + 64, (uint8_t)NO_PIECE);
    }

    // En-passant square only enters the hash if the side to move can really capture there.
    bool epHashed() const { return ep >= 0 && (pawnAtt[stm ^ 1][ep] & pc[stm][PAWN]); }

    void addPiece(int c, int p, int sq) {
        pc[c][p] |= bit(sq); occ[c] |= bit(sq); all |= bit(sq); mb[sq] = p; key ^= zPiece[c][p][sq];
        if (p == PAWN) pawnKey ^= zPiece[c][p][sq];
        else {
            nonPawnKey[c] ^= zPiece[c][p][sq];
            if (p == KNIGHT || p == BISHOP || p == KING) minorKey ^= zPiece[c][p][sq];
        }
    }
    void removePiece(int c, int p, int sq) {
        pc[c][p] &= ~bit(sq); occ[c] &= ~bit(sq); all &= ~bit(sq); mb[sq] = NO_PIECE; key ^= zPiece[c][p][sq];
        if (p == PAWN) pawnKey ^= zPiece[c][p][sq];
        else {
            nonPawnKey[c] ^= zPiece[c][p][sq];
            if (p == KNIGHT || p == BISHOP || p == KING) minorKey ^= zPiece[c][p][sq];
        }
    }
    void movePiece(int c, int p, int from, int to) {
        const U64 ft = bit(from) | bit(to);
        pc[c][p] ^= ft; occ[c] ^= ft; all ^= ft;
        mb[from] = NO_PIECE; mb[to] = (uint8_t)p;
        const U64 zk = zPiece[c][p][from] ^ zPiece[c][p][to];
        key ^= zk;
        if (p == PAWN) pawnKey ^= zk;
        else {
            nonPawnKey[c] ^= zk;
            if (p == KNIGHT || p == BISHOP || p == KING) minorKey ^= zk;
        }
    }

    bool setFen(const std::string& fen) {
        *this = Board();
        std::istringstream ss(fen);
        std::string place, side, cast, epS;
        if (!(ss >> place >> side >> cast >> epS)) return false;
        int r = 7, f = 0;
        for (char ch : place) {
            if (ch == '/') { r--; f = 0; }
            else if (isdigit(ch)) f += ch - '0';
            else {
                int c = isupper(ch) ? WHITE : BLACK;
                int p;
                switch (tolower(ch)) {
                    case 'p': p = PAWN; break;   case 'n': p = KNIGHT; break;
                    case 'b': p = BISHOP; break; case 'r': p = ROOK; break;
                    case 'q': p = QUEEN; break;  case 'k': p = KING; break;
                    default: return false;
                }
                if (r < 0 || f > 7) return false;
                addPiece(c, p, r * 8 + f++);
            }
        }
        // Both sides need exactly one king, otherwise lsb(0) etc. is undefined behaviour.
        if (popcount(pc[WHITE][KING]) != 1 || popcount(pc[BLACK][KING]) != 1) return false;
        stm = (side == "w") ? WHITE : BLACK;
        std::fill(g_castle.mask, g_castle.mask + 64, (uint8_t)15);
        g_castle.king[WHITE] = (int8_t)lsb(pc[WHITE][KING]);
        g_castle.king[BLACK] = (int8_t)lsb(pc[BLACK][KING]);
        g_castle.rook[WHITE][0] = g_castle.rook[WHITE][1] = -1;
        g_castle.rook[BLACK][0] = g_castle.rook[BLACK][1] = -1;
        auto enableCastle = [&](int c, bool qside, int rSq) {
            const int base = c == WHITE ? 0 : 56;
            const int kSq = g_castle.king[c];
            if ((kSq & 56) != base || (rSq & 56) != base) return;
            if (!(pc[c][ROOK] & bit(rSq))) return;
            if (qside ? (rSq >= kSq) : (rSq <= kSq)) return;
            const int right = c == WHITE ? (qside ? WQ : WK) : (qside ? BQ : BK);
            castling |= right;
            g_castle.rook[c][qside ? 1 : 0] = (int8_t)rSq;
        };
        for (char ch : cast) {
            if (ch == 'K' || ch == 'k') {
                const int c = (ch == 'K') ? WHITE : BLACK;
                const int base = c == WHITE ? 0 : 56;
                for (int f = 7; f > (g_castle.king[c] & 7); f--) {
                    if (pc[c][ROOK] & bit(base + f)) { enableCastle(c, false, base + f); break; }
                }
            } else if (ch == 'Q' || ch == 'q') {
                const int c = (ch == 'Q') ? WHITE : BLACK;
                const int base = c == WHITE ? 0 : 56;
                for (int f = 0; f < (g_castle.king[c] & 7); f++) {
                    if (pc[c][ROOK] & bit(base + f)) { enableCastle(c, true, base + f); break; }
                }
            } else if (ch >= 'A' && ch <= 'H') {
                const int rSq = ch - 'A';
                enableCastle(WHITE, rSq < g_castle.king[WHITE], rSq);
            } else if (ch >= 'a' && ch <= 'h') {
                const int rSq = 56 + (ch - 'a');
                enableCastle(BLACK, rSq < g_castle.king[BLACK], rSq);
            }
        }
        if (castling & WK) { g_castle.mask[g_castle.king[WHITE]] &= ~WK; g_castle.mask[g_castle.rook[WHITE][0]] &= ~WK; }
        if (castling & WQ) { g_castle.mask[g_castle.king[WHITE]] &= ~WQ; g_castle.mask[g_castle.rook[WHITE][1]] &= ~WQ; }
        if (castling & BK) { g_castle.mask[g_castle.king[BLACK]] &= ~BK; g_castle.mask[g_castle.rook[BLACK][0]] &= ~BK; }
        if (castling & BQ) { g_castle.mask[g_castle.king[BLACK]] &= ~BQ; g_castle.mask[g_castle.rook[BLACK][1]] &= ~BQ; }
        ep = -1;
        if (epS.size() >= 2 && epS[0] >= 'a' && epS[0] <= 'h' && epS[1] >= '1' && epS[1] <= '8')
            ep = (epS[0] - 'a') + (epS[1] - '1') * 8;
        if (!(ss >> half)) half = 0;
        if (!(ss >> full)) full = 1;
        key ^= zCastle[castling];
        if (epHashed()) key ^= zEp[ep & 7];
        if (stm == BLACK) key ^= zSide;
        return true;
    }

    // All pieces (both colors) attacking `sq`, given an occupancy (used by SEE with x-rays).
    U64 attackersTo(int sq, U64 o) const {
        return (pawnAtt[BLACK][sq] & pc[WHITE][PAWN]) | (pawnAtt[WHITE][sq] & pc[BLACK][PAWN]) |
               (knightAtt[sq] & (pc[WHITE][KNIGHT] | pc[BLACK][KNIGHT])) |
               (kingAtt[sq] & (pc[WHITE][KING] | pc[BLACK][KING])) |
               (bishopAtt(sq, o) & (pc[WHITE][BISHOP] | pc[BLACK][BISHOP] | pc[WHITE][QUEEN] | pc[BLACK][QUEEN])) |
               (rookAtt(sq, o) & (pc[WHITE][ROOK] | pc[BLACK][ROOK] | pc[WHITE][QUEEN] | pc[BLACK][QUEEN]));
    }

    bool attackedOcc(int sq, int by, U64 occ) const {
        if (pawnAtt[by ^ 1][sq] & pc[by][PAWN]) return true;
        if (knightAtt[sq] & pc[by][KNIGHT]) return true;
        if (kingAtt[sq] & pc[by][KING]) return true;
        const U64 diag = pc[by][BISHOP] | pc[by][QUEEN];
        if ((bishopEmptyAtt[sq] & diag) && (bishopAtt(sq, occ) & diag)) return true;
        const U64 orth = pc[by][ROOK] | pc[by][QUEEN];
        if ((rookEmptyAtt[sq] & orth) && (rookAtt(sq, occ) & orth)) return true;
        return false;
    }

    // Is `sq` attacked by any piece of color `by`?
    bool attacked(int sq, int by) const { return attackedOcc(sq, by, all); }

    bool inCheck(int c) const {
        return attacked(lsb(pc[c][KING]), c ^ 1);
    }

    struct PinCheckInfo {
        int ksq = 0, oppKsq = 0;
        U64 checkers = 0;
        U64 pinned = 0;        // own pieces pinned to own king
        U64 dcCandidates = 0;  // own pieces blocking a slider ray to opponent king
        U64 checkSq[6] = {};   // destination squares giving direct check per piece type
        bool hasCheckInfo = false;
    };

    PinCheckInfo computePinInfo(bool knownNotCheck = false) const {
        const int us = stm, them = us ^ 1;
        PinCheckInfo ci;
        ci.ksq = lsb(pc[us][KING]);
        const U64 diag = pc[them][BISHOP] | pc[them][QUEEN];
        const U64 orth = pc[them][ROOK]   | pc[them][QUEEN];
        if (!knownNotCheck) {
            ci.checkers = (pawnAtt[us][ci.ksq] & pc[them][PAWN]) |
                          (knightAtt[ci.ksq] & pc[them][KNIGHT]);
            if (bishopEmptyAtt[ci.ksq] & diag) ci.checkers |= bishopAtt(ci.ksq, all) & diag;
            if (rookEmptyAtt[ci.ksq]   & orth) ci.checkers |= rookAtt(ci.ksq, all) & orth;
        }
        U64 snipers = ((bishopEmptyAtt[ci.ksq] & diag) | (rookEmptyAtt[ci.ksq] & orth)) & ~ci.checkers;
        while (snipers) {
            const int s = popLsb(snipers);
            const U64 b = betweenBB[ci.ksq][s] & all;
            if (b && !(b & (b - 1))) ci.pinned |= b & occ[us];
        }
        return ci;
    }

    void fillCheckInfo(PinCheckInfo& ci) const {
        if (ci.hasCheckInfo) return;
        const int us = stm, them = us ^ 1;
        ci.oppKsq = lsb(pc[them][KING]);
        U64 ourSnipers = (bishopEmptyAtt[ci.oppKsq] & (pc[us][BISHOP] | pc[us][QUEEN])) |
                         (rookEmptyAtt[ci.oppKsq]   & (pc[us][ROOK]   | pc[us][QUEEN]));
        while (ourSnipers) {
            const int s = popLsb(ourSnipers);
            const U64 b = betweenBB[ci.oppKsq][s] & all;
            if (b && !(b & (b - 1))) ci.dcCandidates |= b & occ[us];
        }
        ci.checkSq[PAWN]   = pawnAtt[them][ci.oppKsq];
        ci.checkSq[KNIGHT] = knightAtt[ci.oppKsq];
        ci.checkSq[BISHOP] = bishopAtt(ci.oppKsq, all);
        ci.checkSq[ROOK]   = rookAtt(ci.oppKsq, all);
        ci.checkSq[QUEEN]  = ci.checkSq[BISHOP] | ci.checkSq[ROOK];
        ci.checkSq[KING]   = 0;
        ci.hasCheckInfo = true;
    }

    PinCheckInfo computePinCheck(bool knownNotCheck = false) const {
        PinCheckInfo ci = computePinInfo(knownNotCheck);
        fillCheckInfo(ci);
        return ci;
    }

    bool isLegal(const Move& m, const PinCheckInfo& ci) const {
        const int us = stm, them = us ^ 1;
        if (m.flags & F_EP) {
            const int capSq = us == WHITE ? m.to - 8 : m.to + 8;
            const U64 occAfter = (all ^ bit(m.from) ^ bit(capSq)) | bit(m.to);
            return !(pawnAtt[us][ci.ksq] & pc[them][PAWN] & ~bit(capSq)) &&
                   !(knightAtt[ci.ksq] & pc[them][KNIGHT]) &&
                   !(bishopAtt(ci.ksq, occAfter) & (pc[them][BISHOP] | pc[them][QUEEN])) &&
                   !(rookAtt(ci.ksq, occAfter)   & (pc[them][ROOK]   | pc[them][QUEEN]));
        }
        const int p = mb[m.from];
        if (p == KING) {
            if (m.flags & F_CASTLE) return true;
            return !attackedOcc(m.to, them, all ^ bit(ci.ksq));
        }
        if (ci.checkers) {
            if (ci.checkers & (ci.checkers - 1)) return false;
            if (ci.pinned & bit(m.from)) return false;
            const int checkerSq = lsb(ci.checkers);
            return ((betweenBB[ci.ksq][checkerSq] | ci.checkers) & bit(m.to)) != 0;
        }
        return !(ci.pinned & bit(m.from)) || ((lineBB[ci.ksq][m.from] & bit(m.to)) != 0);
    }

    bool givesCheck(const Move& m, const PinCheckInfo& ci) const {
        const int us = stm;
        const int p = mb[m.from];
        if (!m.promo && !(m.flags & (F_EP | F_CASTLE))) {
            if (ci.checkSq[p] & bit(m.to)) return true;
            if ((ci.dcCandidates & bit(m.from)) && !(lineBB[ci.oppKsq][m.from] & bit(m.to))) return true;
            return false;
        }
        if (m.flags & F_CASTLE) {
            const int base = us == WHITE ? 0 : 56;
            const bool kside = m.to > m.from;
            const int kTo = base + (kside ? 6 : 2);
            const int rTo = base + (kside ? 5 : 3);
            const U64 occAfter = (all ^ bit(m.from) ^ bit(m.to)) | bit(kTo) | bit(rTo);
            return (rookAtt(rTo, occAfter) & bit(ci.oppKsq)) != 0;
        }
        if (m.flags & F_EP) {
            if (ci.checkSq[PAWN] & bit(m.to)) return true;
            const int capSq = us == WHITE ? m.to - 8 : m.to + 8;
            const U64 occAfter = (all ^ bit(m.from) ^ bit(capSq)) | bit(m.to);
            return ((bishopAtt(ci.oppKsq, occAfter) & (pc[us][BISHOP] | pc[us][QUEEN])) |
                    (rookAtt(ci.oppKsq, occAfter)   & (pc[us][ROOK]   | pc[us][QUEEN]))) != 0;
        }
        const U64 occAfter = (all ^ bit(m.from)) | bit(m.to);
        const U64 promoAtt = m.promo == KNIGHT ? knightAtt[m.to]
                           : m.promo == BISHOP ? bishopAtt(m.to, occAfter)
                           : m.promo == ROOK   ? rookAtt(m.to, occAfter)
                                               : (bishopAtt(m.to, occAfter) | rookAtt(m.to, occAfter));
        if (promoAtt & bit(ci.oppKsq)) return true;
        if ((ci.dcCandidates & bit(m.from)) && !(lineBB[ci.oppKsq][m.from] & bit(m.to))) return true;
        return false;
    }

    void make(const Move& m) {
        int us = stm, them = us ^ 1;
        int p = mb[m.from];
        key ^= zCastle[castling];
        if (epHashed()) key ^= zEp[ep & 7];
        bool capture = m.flags & (F_CAPTURE | F_EP);
        if (m.flags & F_EP) removePiece(them, PAWN, us == WHITE ? m.to - 8 : m.to + 8);
        else if (m.flags & F_CAPTURE) removePiece(them, mb[m.to], m.to);
        if (m.flags & F_CASTLE) {
            const int base = us == WHITE ? 0 : 56;
            const bool kside = m.to > m.from;
            const int kTo = base + (kside ? 6 : 2);
            const int rTo = base + (kside ? 5 : 3);
            removePiece(us, KING, m.from);
            removePiece(us, ROOK, m.to);
            addPiece(us, KING, kTo);
            addPiece(us, ROOK, rTo);
        } else if (!m.promo) {
            movePiece(us, p, m.from, m.to);
        } else {
            removePiece(us, p, m.from);
            addPiece(us, m.promo, m.to);
        }
        ep = (m.flags & F_DOUBLE) ? (m.from + m.to) / 2 : -1;
        castling &= g_castle.mask[m.from] & g_castle.mask[m.to];
        key ^= zCastle[castling] ^ zSide;
        half = (p == PAWN || capture) ? 0 : half + 1;
        if (us == BLACK) full++;
        stm = them;
        if (epHashed()) key ^= zEp[ep & 7];
    }

    // Pass the move (null move pruning). half = 0 so repetition checks never look through it.
    void makeNull() {
        if (epHashed()) key ^= zEp[ep & 7];
        ep = -1;
        key ^= zSide;
        half = 0;
        stm ^= 1;
    }

    bool hasNonPawnMaterial(int c) const {
        return (pc[c][KNIGHT] | pc[c][BISHOP] | pc[c][ROOK] | pc[c][QUEEN]) != 0;
    }

    // capsOnly: captures, en passant and promotions only (quiescence search, when not in check).
    bool canCastle(int us, bool kside) const {
        const int right = us == WHITE ? (kside ? WK : WQ) : (kside ? BK : BQ);
        if (!(castling & right)) return false;
        const int kFrom = g_castle.king[us];
        const int rFrom = g_castle.rook[us][kside ? 0 : 1];
        if (rFrom < 0) return false;
        const int base = us == WHITE ? 0 : 56;
        const int kTo = base + (kside ? 6 : 2);
        const int rTo = base + (kside ? 5 : 3);
        const U64 pathOcc = all ^ bit(kFrom) ^ bit(rFrom);
        const U64 kPath = betweenBB[kFrom][kTo] | bit(kTo);
        const U64 rPath = betweenBB[rFrom][rTo] | bit(rTo);
        if (pathOcc & (kPath | rPath)) return false;
        const int them = us ^ 1;
        const U64 occNoRook = all ^ bit(rFrom);
        const int step = kTo >= kFrom ? 1 : -1;
        for (int sq = kFrom; ; sq += step) {
            if (attackedOcc(sq, them, occNoRook)) return false;
            if (sq == kTo) break;
        }
        return true;
    }

    void genPseudo(MoveList& ml, bool capsOnly = false) const {
        int us = stm, them = us ^ 1;
        U64 notOwn = capsOnly ? occ[them] : ~occ[us];

        // Pawns
        int up = us == WHITE ? 8 : -8;
        int startRank = us == WHITE ? 1 : 6;
        int promoRank = us == WHITE ? 7 : 0;
        U64 pawns = pc[us][PAWN];
        while (pawns) {
            int from = popLsb(pawns);
            int to = from + up;
            if (!(all & bit(to))) {
                if (to / 8 == promoRank) { for (int pr = QUEEN; pr >= KNIGHT; pr--) ml.add(from, to, 0, pr); }
                else if (!capsOnly) {
                    ml.add(from, to);
                    if (from / 8 == startRank && !(all & bit(to + up))) ml.add(from, to + up, F_DOUBLE);
                }
            }
            U64 caps = pawnAtt[us][from] & occ[them];
            while (caps) {
                int t = popLsb(caps);
                if (t / 8 == promoRank) { for (int pr = QUEEN; pr >= KNIGHT; pr--) ml.add(from, t, F_CAPTURE, pr); }
                else ml.add(from, t, F_CAPTURE);
            }
            if (ep >= 0 && (pawnAtt[us][from] & bit(ep))) ml.add(from, ep, F_EP);
        }

        auto emitMoves = [&](int from, U64 targets) {
            while (targets) {
                int t = popLsb(targets);
                ml.add(from, t, (occ[them] & bit(t)) ? F_CAPTURE : 0);
            }
        };
        U64 b;
        b = pc[us][KNIGHT]; while (b) { int s = popLsb(b); emitMoves(s, knightAtt[s] & notOwn); }
        b = pc[us][BISHOP]; while (b) { int s = popLsb(b); emitMoves(s, bishopAtt(s, all) & notOwn); }
        b = pc[us][ROOK];   while (b) { int s = popLsb(b); emitMoves(s, rookAtt(s, all) & notOwn); }
        b = pc[us][QUEEN];  while (b) { int s = popLsb(b); emitMoves(s, (bishopAtt(s, all) | rookAtt(s, all)) & notOwn); }
        b = pc[us][KING];   while (b) { int s = popLsb(b); emitMoves(s, kingAtt[s] & notOwn); }

        // Castling (standard & Chess960; encoded as kingSq -> rookSq)
        const int kRight = us == WHITE ? WK : BK, qRight = us == WHITE ? WQ : BQ;
        if (!capsOnly && (castling & (kRight | qRight))) {
            if (canCastle(us, true))  ml.add(g_castle.king[us], g_castle.rook[us][0], F_CASTLE);
            if (canCastle(us, false)) ml.add(g_castle.king[us], g_castle.rook[us][1], F_CASTLE);
        }
    }

    // Disjoint complement of genPseudo(ml, true): quiet pawn pushes (non-promo), quiet piece moves, and castling.
    void genQuiets(MoveList& ml) const {
        const int us = stm;
        const U64 empty = ~all;

        const int up = us == WHITE ? 8 : -8;
        const int startRank = us == WHITE ? 1 : 6;
        const int promoRank = us == WHITE ? 7 : 0;
        U64 pawns = pc[us][PAWN];
        while (pawns) {
            const int from = popLsb(pawns);
            const int to = from + up;
            if (!(all & bit(to)) && (to / 8) != promoRank) {
                ml.add(from, to);
                if (from / 8 == startRank && !(all & bit(to + up))) ml.add(from, to + up, F_DOUBLE);
            }
        }

        auto emitQuiets = [&](int from, U64 targets) {
            while (targets) ml.add(from, popLsb(targets), 0);
        };
        U64 b;
        b = pc[us][KNIGHT]; while (b) { int s = popLsb(b); emitQuiets(s, knightAtt[s] & empty); }
        b = pc[us][BISHOP]; while (b) { int s = popLsb(b); emitQuiets(s, bishopAtt(s, all) & empty); }
        b = pc[us][ROOK];   while (b) { int s = popLsb(b); emitQuiets(s, rookAtt(s, all) & empty); }
        b = pc[us][QUEEN];  while (b) { int s = popLsb(b); emitQuiets(s, (bishopAtt(s, all) | rookAtt(s, all)) & empty); }
        b = pc[us][KING];   while (b) { int s = popLsb(b); emitQuiets(s, kingAtt[s] & empty); }

        const int kRight = us == WHITE ? WK : BK, qRight = us == WHITE ? WQ : BQ;
        if (castling & (kRight | qRight)) {
            if (canCastle(us, true))  ml.add(g_castle.king[us], g_castle.rook[us][0], F_CASTLE);
            if (canCastle(us, false)) ml.add(g_castle.king[us], g_castle.rook[us][1], F_CASTLE);
        }
    }

    void genLegal(MoveList& out) const {
        const PinCheckInfo ci = computePinInfo();
        if (ci.checkers & (ci.checkers - 1)) {  // double check: only king evasions are possible
            const int us = stm, them = us ^ 1;
            U64 targets = kingAtt[ci.ksq] & ~occ[us];
            const U64 occKingless = all ^ bit(ci.ksq);
            while (targets) {
                const int t = popLsb(targets);
                if (!attackedOcc(t, them, occKingless))
                    out.add(ci.ksq, t, (occ[them] & bit(t)) ? F_CAPTURE : 0);
            }
            return;
        }
        MoveList ps;
        genPseudo(ps);
        for (int i = 0; i < ps.n; i++)
            if (isLegal(ps.m[i], ci)) out.m[out.n++] = ps.m[i];
    }
};

// Is `m` exactly a move that Board::genPseudo would generate in `b` (same from/to/promo AND the same flags)?
// Used to trust a transposition-table move before any move generation: a stale or colliding entry must never reach
// Board::make(), which relies on the flags. Legality (own king in check) is still tested by the caller.
bool isPseudoLegal(const Board& b, const Move& m) {
    if (m.from >= 64 || m.to >= 64 || m.from == m.to) return false;
    const int us = b.stm, them = us ^ 1;
    const U64 fromBit = bit(m.from), toBit = bit(m.to);
    if (!(b.occ[us] & fromBit) || (b.occ[us] & toBit)) return false;
    const int p = b.mb[m.from];
    const bool enemyAtTo = (b.occ[them] & toBit) != 0;
    if (p == PAWN) {
        const int up = us == WHITE ? 8 : -8;
        const int startRank = us == WHITE ? 1 : 6, promoRank = us == WHITE ? 7 : 0;
        const bool promoting = m.to / 8 == promoRank;
        if (promoting ? (m.promo < KNIGHT || m.promo > QUEEN) : m.promo != 0) return false;
        const int delta = (int)m.to - (int)m.from;
        if (delta == up) return !(b.all & toBit) && m.flags == 0;
        if (delta == 2 * up)
            return m.from / 8 == startRank && !(b.all & (bit(m.from + up) | toBit)) && m.flags == F_DOUBLE;
        if (pawnAtt[us][m.from] & toBit) {
            if (m.flags == F_EP) return b.ep == (int)m.to;
            return m.flags == F_CAPTURE && enemyAtTo;
        }
        return false;
    }
    if (p == NO_PIECE || m.promo) return false;
    U64 att;
    switch (p) {
        case KNIGHT: att = knightAtt[m.from]; break;
        case BISHOP: att = bishopAtt(m.from, b.all); break;
        case ROOK:   att = rookAtt(m.from, b.all); break;
        case QUEEN:  att = bishopAtt(m.from, b.all) | rookAtt(m.from, b.all); break;
        default: {   // KING
            if (m.flags == F_CASTLE) {
                if (m.from != g_castle.king[us]) return false;
                if (m.to == g_castle.rook[us][0]) return b.canCastle(us, true);
                if (m.to == g_castle.rook[us][1]) return b.canCastle(us, false);
                return false;
            }
            att = kingAtt[m.from];
        }
    }
    return (att & toBit) && m.flags == (enemyAtTo ? F_CAPTURE : 0);
}

bool hasSyzygyDtzFiles(const std::string& path) {
#ifdef _WIN32
    const char pathSeparator = ';';
#else
    const char pathSeparator = ':';
#endif
    std::istringstream paths(path);
    std::string directory;
    while (std::getline(paths, directory, pathSeparator)) {
        std::error_code error;
        std::filesystem::directory_iterator entry(directory, error), end;
        while (!error && entry != end) {
            if (entry->path().extension() == ".rtbz") return true;
            entry.increment(error);
        }
    }
    return false;
}

std::string trimSyzygyPathSegment(const std::string& segment) {
    const size_t first = segment.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const size_t last = segment.find_last_not_of(" \t\r\n");
    return segment.substr(first, last - first + 1);
}

std::string normalizeSyzygyPath(const std::string& path) {
    if (trimSyzygyPathSegment(path) == "<empty>") return "";

    std::vector<std::string> segments;
    std::string segment;
    auto addSegment = [&]() {
        std::string normalized = trimSyzygyPathSegment(segment);
        segment.clear();
        if (normalized.empty()) return;
#ifdef _WIN32
        for (char& ch : normalized) {
            if (ch == '/') ch = '\\';
            ch = (char)std::tolower((unsigned char)ch);
        }
        const bool driveRoot = normalized.size() == 3 &&
            std::isalpha((unsigned char)normalized[0]) &&
            normalized[1] == ':' && normalized[2] == '\\';
        while (!driveRoot && !normalized.empty() &&
               (normalized.back() == '\\' || normalized.back() == '/'))
            normalized.pop_back();
#else
        while (normalized.size() > 1 &&
               (normalized.back() == '/' || normalized.back() == '\\'))
            normalized.pop_back();
#endif
        if (!normalized.empty()) segments.push_back(std::move(normalized));
    };

    for (size_t i = 0; i < path.size(); ++i) {
        const char ch = path[i];
        bool separator = ch == ';';
        if (ch == ':') {
#ifdef _WIN32
            const bool driveColon = segment.size() == 1 &&
                std::isalpha((unsigned char)segment[0]) &&
                i + 1 < path.size() && (path[i + 1] == '\\' || path[i + 1] == '/');
            separator = separator || !driveColon;
#else
            separator = true;
#endif
        }
        if (separator) addSegment();
        else segment.push_back(ch);
    }
    addSegment();

    std::ostringstream normalized;
#ifdef _WIN32
    const char pathSeparator = ';';
#else
    const char pathSeparator = ':';
#endif
    for (size_t i = 0; i < segments.size(); ++i) {
        if (i) normalized << pathSeparator;
        normalized << segments[i];
    }
    return normalized.str();
}

bool configureSyzygy(const std::string& path, std::string& info) {
    std::lock_guard<std::mutex> lock(g_syzygyMutex);
    const std::string normalizedPath = normalizeSyzygyPath(path);
    if (normalizedPath.empty() && g_syzygyPath.empty() && !g_syzygyLargest) {
        info = "Syzygy disabled";
        return true;
    }
    if (!normalizedPath.empty() && normalizedPath == g_syzygyPath && g_syzygyLargest > 0) {
        if (!g_syzygyHasDtz) info = "Syzygy WDL loaded, no DTZ files found; root probing disabled";
        else info = "Syzygy loaded up to " + std::to_string(g_syzygyLargest) + " pieces";
        return true;
    }
    if (!tb_init(normalizedPath.c_str())) {
        g_syzygyPath.clear();
        g_syzygyLargest = 0;
        g_syzygyHasDtz = false;
        info = "Syzygy initialization failed";
        return false;
    }
    g_syzygyPath = normalizedPath;
    g_syzygyLargest = normalizedPath.empty() ? 0 : TB_LARGEST;
    g_syzygyHasDtz = g_syzygyLargest && hasSyzygyDtzFiles(normalizedPath);
    g_syzygyCacheGen.fetch_add(1, std::memory_order_relaxed);
    if (normalizedPath.empty()) info = "Syzygy disabled";
    else if (!g_syzygyLargest) info = "Syzygy path loaded, no tablebase files found";
    else if (!g_syzygyHasDtz) info = "Syzygy WDL loaded, no DTZ files found; root probing disabled";
    else info = "Syzygy loaded up to " + std::to_string(g_syzygyLargest) + " pieces";
    return true;
}

bool mapSyzygyRootMove(const Board& b, unsigned result, Move& best) {
    if (result == TB_RESULT_FAILED || result == TB_RESULT_CHECKMATE ||
        result == TB_RESULT_STALEMATE)
        return false;

    const unsigned from = TB_GET_FROM(result), to = TB_GET_TO(result);
    int promotion = 0;
    switch (TB_GET_PROMOTES(result)) {
        case TB_PROMOTES_QUEEN: promotion = QUEEN; break;
        case TB_PROMOTES_ROOK: promotion = ROOK; break;
        case TB_PROMOTES_BISHOP: promotion = BISHOP; break;
        case TB_PROMOTES_KNIGHT: promotion = KNIGHT; break;
        default: break;
    }
    const bool enPassant = TB_GET_EP(result) != 0;
    MoveList legal;
    b.genLegal(legal);
    for (int i = 0; i < legal.n; i++) {
        const Move& move = legal.m[i];
        if (move.from == from && move.to == to && move.promo == promotion &&
            ((move.flags & F_EP) != 0) == enPassant) {
            best = move;
            return true;
        }
    }
    return false;
}

bool probeSyzygyRoot(const Board& b, Move& best, unsigned& wdl) {
    if (g_syzygyPath.empty() || !g_syzygyLargest || !g_syzygyHasDtz || g_syzygyProbeLimit <= 0 ||
        b.castling != 0 || b.half >= 100 ||
        (int)popcount(b.all) > std::min((int)g_syzygyLargest, g_syzygyProbeLimit))
        return false;

    std::lock_guard<std::mutex> lock(g_syzygyMutex);
    const unsigned result = tb_probe_root(
        b.occ[WHITE], b.occ[BLACK],
        b.pc[WHITE][KING] | b.pc[BLACK][KING],
        b.pc[WHITE][QUEEN] | b.pc[BLACK][QUEEN],
        b.pc[WHITE][ROOK] | b.pc[BLACK][ROOK],
        b.pc[WHITE][BISHOP] | b.pc[BLACK][BISHOP],
        b.pc[WHITE][KNIGHT] | b.pc[BLACK][KNIGHT],
        b.pc[WHITE][PAWN] | b.pc[BLACK][PAWN],
        (unsigned)b.half, b.castling, b.ep < 0 ? 0U : (unsigned)b.ep, b.stm == WHITE, nullptr);
    if (!mapSyzygyRootMove(b, result, best)) return false;
    wdl = TB_GET_WDL(result);
    return true;
}

// In-tree WDL probe range: are tablebases loaded and does the position have few enough pieces?
inline bool syzygyInRange(const Board& b) {
    return g_syzygyLargest != 0 && g_syzygyProbeLimit > 0 &&
           popcount(b.all) <= std::min((int)g_syzygyLargest, g_syzygyProbeLimit);
}
// WDL from the side to move's view (TB_LOSS .. TB_WIN) or TB_RESULT_FAILED. Serialize via g_syzygyMutex on Windows
// to prevent concurrent lazy table-init/probing races in Fathom across Lazy SMP helper threads.
// Fathom requires castling == 0 and rule50 == 0: callers decide what a non-zero halfmove clock means for them.
inline unsigned probeSyzygyWdl(const Board& b) {
    if (b.castling != 0) return TB_RESULT_FAILED;
    struct SyzygyWdlCacheEntry {
        U64 key = 0;
        U64 gen = 0;
        int half = -1;
        int ep = -2;
        unsigned wdl = TB_RESULT_FAILED;
        bool valid = false;
    };
    static thread_local SyzygyWdlCacheEntry cache[4096];

    const U64 gen = g_syzygyCacheGen.load(std::memory_order_relaxed);
    const U64 key = b.key ^
                    (((U64)(uint32_t)std::max(0, b.half)) << 32) ^
                    (((U64)(uint32_t)(b.ep + 2)) << 16) ^
                    ((U64)b.stm << 8);
    SyzygyWdlCacheEntry& entry = cache[key & 4095U];
    if (entry.valid && entry.gen == gen && entry.key == key &&
        entry.half == b.half && entry.ep == b.ep) {
        return entry.wdl;
    }

    unsigned wdl;
    {
        std::lock_guard<std::mutex> lock(g_syzygyMutex);
        wdl = tb_probe_wdl(
            b.occ[WHITE], b.occ[BLACK],
            b.pc[WHITE][KING] | b.pc[BLACK][KING],
            b.pc[WHITE][QUEEN] | b.pc[BLACK][QUEEN],
            b.pc[WHITE][ROOK] | b.pc[BLACK][ROOK],
            b.pc[WHITE][BISHOP] | b.pc[BLACK][BISHOP],
            b.pc[WHITE][KNIGHT] | b.pc[BLACK][KNIGHT],
            b.pc[WHITE][PAWN] | b.pc[BLACK][PAWN],
            0U, 0U, b.ep < 0 ? 0U : (unsigned)b.ep, b.stm == WHITE);
    }
    entry = {key, gen, b.half, b.ep, wdl, true};
    return wdl;
}

// ---------- Static exchange evaluation ----------
// Material outcome (centipawns, from the mover's view) of the full capture sequence on m.to.
const int SEE_VAL[7] = {100, 320, 330, 500, 900, 20000, 0};
int see(const Board& b, const Move& m) {
    int to = m.to, from = m.from;
    int victim = (m.flags & F_EP) ? PAWN : b.mb[to];
    int gain[34], d = 0;
    gain[0] = victim == NO_PIECE ? 0 : SEE_VAL[victim];
    if (m.promo) gain[0] += SEE_VAL[m.promo] - SEE_VAL[PAWN];
    int attPiece = m.promo ? m.promo : b.mb[from];
    U64 o = b.all ^ bit(from);
    if (m.flags & F_EP) o ^= bit(b.stm == WHITE ? to - 8 : to + 8);
    U64 diag = b.pc[WHITE][BISHOP] | b.pc[BLACK][BISHOP] | b.pc[WHITE][QUEEN] | b.pc[BLACK][QUEEN];
    U64 orth = b.pc[WHITE][ROOK] | b.pc[BLACK][ROOK] | b.pc[WHITE][QUEEN] | b.pc[BLACK][QUEEN];
    U64 att = b.attackersTo(to, o) & o;
    int side = b.stm ^ 1;
    while (true) {
        d++;
        gain[d] = SEE_VAL[attPiece] - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) break;  // neither side can improve
        U64 sideAtt = att & b.occ[side];
        if (!sideAtt) break;
        int p = PAWN;
        while (!(sideAtt & b.pc[side][p])) p++;
        if (p == KING && (att & b.occ[side ^ 1])) break;  // king can't capture into a defended square
        U64 sq = sideAtt & b.pc[side][p];
        sq &= -sq;
        o ^= sq;
        if (p == PAWN || p == BISHOP || p == QUEEN) att |= bishopAtt(to, o) & diag;
        if (p == ROOK || p == QUEEN) att |= rookAtt(to, o) & orth;
        att &= o;
        attPiece = p;
        side ^= 1;
    }
    while (--d) gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
    return gain[0];
}

// Fast early-exit SEE: returns true iff static exchange outcome >= threshold.
bool see_ge(const Board& b, const Move& m, int threshold) {
    const int to = m.to, from = m.from;
    const int victim = (m.flags & F_EP) ? PAWN : b.mb[to];
    int swap = (victim == NO_PIECE ? 0 : SEE_VAL[victim]) - threshold;
    if (m.promo) swap += SEE_VAL[m.promo] - SEE_VAL[PAWN];
    if (swap < 0) return false;
    int attPiece = m.promo ? m.promo : b.mb[from];
    swap = SEE_VAL[attPiece] - swap;
    if (swap <= 0) return true;

    U64 o = b.all ^ bit(from);
    if (m.flags & F_EP) o ^= bit(b.stm == WHITE ? to - 8 : to + 8);
    const U64 diag = b.pc[WHITE][BISHOP] | b.pc[BLACK][BISHOP] | b.pc[WHITE][QUEEN] | b.pc[BLACK][QUEEN];
    const U64 orth = b.pc[WHITE][ROOK] | b.pc[BLACK][ROOK] | b.pc[WHITE][QUEEN] | b.pc[BLACK][QUEEN];
    U64 att = b.attackersTo(to, o) & o;
    int side = b.stm ^ 1;
    int res = 1;
    while (true) {
        U64 sideAtt = att & b.occ[side];
        if (!sideAtt) break;
        res ^= 1;
        int p = PAWN;
        while (!(sideAtt & b.pc[side][p])) p++;
        if (p == KING && (att & b.occ[side ^ 1])) { res ^= 1; break; }
        swap = SEE_VAL[p] - swap;
        if (swap < res) break;
        U64 sq = sideAtt & b.pc[side][p];
        sq &= -sq;
        o ^= sq;
        if (p == PAWN || p == BISHOP || p == QUEEN) att |= bishopAtt(to, o) & diag;
        if (p == ROOK || p == QUEEN) att |= rookAtt(to, o) & orth;
        att &= o;
        side ^= 1;
    }
    return res != 0;
}

// ---------- Perft ----------
U64 perft(const Board& b, int depth) {
    MoveList ml;
    b.genLegal(ml);
    if (depth == 1) return ml.n;
    U64 nodes = 0;
    for (int i = 0; i < ml.n; i++) {
        Board c = b;
        c.make(ml.m[i]);
        nodes += perft(c, depth - 1);
    }
    return nodes;
}

// ---------- Evaluation ----------
// Tables are written as you'd see the board: first row = rank 8, last row = rank 1
// (from White's point of view). "Simplified Evaluation Function" by T. Michniewski.
const int PIECE_VAL[6] = {100, 320, 330, 500, 900, 0};
const int PST[5][64] = {
    {  // pawn
      0,  0,  0,  0,  0,  0,  0,  0,
     50, 50, 50, 50, 50, 50, 50, 50,
     10, 10, 20, 30, 30, 20, 10, 10,
      5,  5, 10, 25, 25, 10,  5,  5,
      0,  0,  0, 20, 20,  0,  0,  0,
      5, -5,-10,  0,  0,-10, -5,  5,
      5, 10, 10,-20,-20, 10, 10,  5,
      0,  0,  0,  0,  0,  0,  0,  0},
    {  // knight
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50},
    {  // bishop
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20},
    {  // rook
      0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0},
    {  // queen
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20}};
const int KING_MG[64] = {
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20};
const int KING_EG[64] = {
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50};
const int PHASE_W[6] = {0, 1, 1, 2, 4, 0};  // total = 24 at the start
const int PASSED_BONUS[8] = {0, 5, 10, 20, 35, 60, 100, 0};  // by rank from the pawn's own side
const int MOB_BASE[5] = {0, 4, 6, 7, 14};
const int MOB_W[5]    = {0, 4, 4, 2, 1};

// K vs K and K+single minor vs K cannot be won.
bool insufficientMaterial(const Board& b) {
    return !(b.pc[WHITE][PAWN] | b.pc[BLACK][PAWN] | b.pc[WHITE][ROOK] | b.pc[BLACK][ROOK] |
             b.pc[WHITE][QUEEN] | b.pc[BLACK][QUEEN]) &&
           popcount(b.pc[WHITE][KNIGHT] | b.pc[BLACK][KNIGHT] | b.pc[WHITE][BISHOP] | b.pc[BLACK][BISHOP]) <= 1;
}

int passedPawnRaceScore(const Board& b, bool accountDoublePush = false) {
    static constexpr int BONUS[8] = {0, 0, 8, 16, 30, 50, 80, 0};
    int phase = 0;
    for (int c = 0; c < 2; c++)
        for (int p = KNIGHT; p <= QUEEN; p++)
            phase += PHASE_W[p] * popcount(b.pc[c][p]);
    phase = std::min(phase, 24);

    const int kingSq[2] = {lsb(b.pc[WHITE][KING]), lsb(b.pc[BLACK][KING])};
    int score = 0;
    for (int c = 0; c < 2; c++) {
        U64 pawns = b.pc[c][PAWN];
        const U64 enemyPawns = b.pc[c ^ 1][PAWN];
        const U64 pawnAttacks = pawnAttacksBB(c, b.pc[c][PAWN]);
        while (pawns) {
            const int sq = popLsb(pawns);
            if (passedMask[c][sq] & enemyPawns) continue;

            const int rank = c == WHITE ? sq / 8 + 1 : 8 - sq / 8;
            int bonus = BONUS[rank];
            const int step = c == WHITE ? 8 : -8;
            bool clearPath = true;
            for (int next = sq + step; next >= 0 && next < 64; next += step) {
                if (b.all & bit(next)) {
                    clearPath = false;
                    break;
                }
            }

            if (clearPath) {
                const int promoSq = (sq & 7) + (c == WHITE ? 56 : 0);
                int movesToPromote = 8 - rank;
                if (accountDoublePush && ((c == WHITE && rank == 2) || (c == BLACK && rank == 7)))
                    movesToPromote--;
                const auto distance = [](int a, int z) {
                    return std::max(std::abs(a / 8 - z / 8), std::abs(a % 8 - z % 8));
                };
                const int enemyDistance = distance(kingSq[c ^ 1], promoSq);
                const int ownDistance = distance(kingSq[c], promoSq);
                if (enemyDistance <= movesToPromote + (b.stm == (c ^ 1) ? 1 : 0))
                    bonus = bonus * 2 / 3;
                else
                    bonus += 12;
                if (ownDistance <= movesToPromote) bonus += 8;
            } else {
                bonus = bonus * 2 / 3;
            }

            if (pawnAttacks & bit(sq)) bonus += 8;
            bonus = bonus * (16 + (24 - phase) / 3) / 24;
            score += c == WHITE ? bonus : -bonus;
        }
    }
    return score;
}

int connectedPawnScore(const Board& b) {
    static constexpr int BONUS[8] = {0, 0, 4, 6, 8, 10, 12, 0};
    int score = 0;
    for (int c = 0; c < 2; c++) {
        const U64 pawns = b.pc[c][PAWN];
        const U64 supported = pawnAttacksBB(c, pawns);
        U64 remaining = pawns;
        while (remaining) {
            const int sq = popLsb(remaining);
            const int rank = c == WHITE ? sq / 8 + 1 : 8 - sq / 8;
            const U64 sameRank = 0xFFULL << (8 * (sq / 8));
            const bool linked = (supported & bit(sq)) ||
                                (pawns & adjFileMask[sq & 7] & sameRank);
            if (linked) score += (c == WHITE ? 1 : -1) * BONUS[rank];
        }
    }
    return score;
}

int xrayDefenseScore(const Board& b) {
    static constexpr int DR[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static constexpr int DF[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    int penalty[2][64] = {};

    for (int attacker = 0; attacker < 2; attacker++) {
        const int defender = attacker ^ 1;
        U64 sliders = b.pc[attacker][BISHOP] | b.pc[attacker][ROOK] | b.pc[attacker][QUEEN];
        while (sliders) {
            const int from = popLsb(sliders);
            const int piece = b.mb[from];
            const int rank = from / 8, file = from % 8;
            for (int dir = 0; dir < 8; dir++) {
                const bool diagonal = dir >= 4;
                if ((piece == BISHOP && !diagonal) || (piece == ROOK && diagonal)) continue;
                int r = rank + DR[dir], f = file + DF[dir], blocker = -1;
                while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                    const int sq = r * 8 + f;
                    if (b.all & bit(sq)) {
                        if (blocker < 0) {
                            if (b.occ[attacker] & bit(sq)) break;
                            blocker = sq;
                        } else {
                            if ((b.occ[defender] & bit(sq)) && (b.occ[defender] & bit(blocker))) {
                                const int target = b.mb[sq], intervening = b.mb[blocker];
                                int targetPenalty = 0;
                                if (target == KING) {
                                    targetPenalty = 8 + std::min(16, PIECE_VAL[intervening] / 25);
                                } else if (target == QUEEN || target == ROOK) {
                                    targetPenalty = std::min(36, std::max(0, PIECE_VAL[target] - PIECE_VAL[intervening]) / 18);
                                }
                                const int exposedSq = target == KING ? blocker : sq;
                                penalty[defender][exposedSq] = std::max(penalty[defender][exposedSq], targetPenalty);
                            }
                            break;
                        }
                    }
                    r += DR[dir];
                    f += DF[dir];
                }
            }
        }
    }

    int score = 0;
    for (int c = 0; c < 2; c++) {
        for (int sq = 0; sq < 64; sq++) score += (c == WHITE ? -1 : 1) * penalty[c][sq];
    }
    return score;
}

int passedPawnDefenseScore(const Board& b) {
    static constexpr int BONUS[8] = {0, 0, 0, 8, 18, 32, 48, 0};
    const int kingSq[2] = {lsb(b.pc[WHITE][KING]), lsb(b.pc[BLACK][KING])};
    int score[2] = {0, 0};

    for (int c = 0; c < 2; c++) {
        const int defender = c ^ 1;
        U64 pawns = b.pc[c][PAWN];
        const U64 enemyPawns = b.pc[defender][PAWN];
        while (pawns) {
            const int sq = popLsb(pawns);
            if (passedMask[c][sq] & enemyPawns) continue;

            const int rank = c == WHITE ? sq / 8 + 1 : 8 - sq / 8;
            if (rank < 4 || rank > 7) continue;

            const int step = c == WHITE ? 8 : -8;
            int blockSq = -1, movesToBlock = 0;
            bool clearPath = true;
            for (int next = sq + step; next >= 0 && next < 64; next += step) {
                movesToBlock++;
                if (b.all & bit(next)) {
                    clearPath = false;
                    blockSq = next;
                    break;
                }
            }

            if (!clearPath) {
                if ((b.occ[defender] & bit(blockSq)) && b.mb[blockSq] != KING)
                    score[defender] += 12 + (rank - 4) * 4;
                continue;
            }

            int bonus = BONUS[rank];
            const int promoSq = (sq & 7) + (c == WHITE ? 56 : 0);
            const auto distance = [](int a, int z) {
                return std::max(std::abs(a / 8 - z / 8), std::abs(a % 8 - z % 8));
            };

            int kingIntercept = 99;
            for (int next = sq + step; next >= 0 && next < 64; next += step) {
                const int pawnMoves = c == WHITE ? next / 8 - sq / 8 : sq / 8 - next / 8;
                if (distance(kingSq[defender], next) <= pawnMoves + (b.stm == defender ? 1 : 0))
                    kingIntercept = std::min(kingIntercept, pawnMoves);
            }
            if (kingIntercept < 99) bonus = bonus * 2 / 3;
            if (distance(kingSq[defender], promoSq) <= 8 - rank + (b.stm == defender ? 1 : 0))
                bonus = bonus * 2 / 3;

            const int pushSq = sq + step;
            if (pushSq >= 0 && pushSq < 64) {
                const U64 attackers = b.attackersTo(pushSq, b.all) & b.occ[defender];
                const U64 supporters = b.attackersTo(pushSq, b.all) & b.occ[c];
                if (attackers && popcount(attackers) >= popcount(supporters))
                    bonus = bonus * 2 / 3;
            }
            score[c] += bonus;
        }
    }
    return score[WHITE] - score[BLACK];
}

extern int g_feat;

// The x-ray / pin loops are expensive and the net already sees pins and batteries, so they only run for the
// handcrafted evaluation; the (cheaper) passed-pawn blockability term stays available for both.
int tacticalDefenseScore(const Board& b) {
    int score = 0;
    if (!g_useNNUE && (g_feat & 16384)) score += xrayDefenseScore(b);
    if (g_feat & 32768) score += passedPawnDefenseScore(b);
    return score;
}

// Score in centipawns from the side-to-move's point of view.
int evaluateHCE(const Board& b) {
    if (insufficientMaterial(b)) return 0;
    int score[2] = {0, 0}, passedScore[2] = {0, 0};
    int phase = 0;
    const U64 pawnAtk[2] = {pawnAttacksBB(WHITE, b.pc[WHITE][PAWN]), pawnAttacksBB(BLACK, b.pc[BLACK][PAWN])};
    for (int c = 0; c < 2; c++) {
        const int them = c ^ 1;
        const U64 ownPawns = b.pc[c][PAWN], oppPawns = b.pc[them][PAWN];
        const U64 mobArea = ~b.occ[c] & ~pawnAtk[them];
        for (int p = 0; p < 5; p++) {
            U64 bb = b.pc[c][p];
            phase += PHASE_W[p] * popcount(bb);
            while (bb) {
                int s = popLsb(bb);
                int idx = (c == WHITE) ? (s ^ 56) : s;  // mirror so tables read from each side's view
                score[c] += PIECE_VAL[p] + PST[p][idx];
                if (p == PAWN) {
                    int rel = (c == WHITE) ? s / 8 : 7 - s / 8;
                    if (!(passedMask[c][s] & oppPawns)) passedScore[c] += PASSED_BONUS[rel];
                    if (!(adjFileMask[s & 7] & ownPawns)) score[c] -= 12;  // isolated
                } else if (p != KING) {
                    U64 att = p == KNIGHT ? knightAtt[s]
                            : p == BISHOP ? bishopAtt(s, b.all)
                            : p == ROOK   ? rookAtt(s, b.all)
                                          : (bishopAtt(s, b.all) | rookAtt(s, b.all));
                    score[c] += MOB_W[p] * (popcount(att & mobArea) - MOB_BASE[p]);
                    if (p == ROOK && !(ownPawns & fileMask[s & 7]))
                        score[c] += (oppPawns & fileMask[s & 7]) ? 10 : 20;  // semi-open / open file
                }
            }
        }
        for (int f = 0; f < 8; f++) {
            int n = popcount(ownPawns & fileMask[f]);
            if (n > 1) score[c] -= 10 * (n - 1);  // doubled pawns
        }
        if (popcount(b.pc[c][BISHOP]) >= 2) score[c] += 30;  // bishop pair
    }
    phase = std::min(phase, 24);
    for (int c = 0; c < 2; c++) {
        int s = lsb(b.pc[c][KING]);
        int idx = (c == WHITE) ? (s ^ 56) : s;
        score[c] += (KING_MG[idx] * phase + KING_EG[idx] * (24 - phase)) / 24;
        score[c] += passedScore[c] * (30 - phase) / 30;                               // passers matter more late
        score[c] += popcount(shieldMask[c][s] & b.pc[c][PAWN]) * 8 * phase / 24;     // pawn shield matters early
    }
    int v = score[WHITE] - score[BLACK] + (b.stm == WHITE ? 8 : -8);  // small tempo bonus
    return b.stm == WHITE ? v : -v;
}


// ---------- NNUE inference ----------
// BCNN uses the legacy shared 768 -> H -> 1 network with incremental search accumulators.
// LCNNUE01 supports eight or sixteen king buckets and eight piece-count output buckets; both perspectives are
// rebuilt from scratch at each evaluation until incremental updates for that format are implemented.
//   .bin version 1: activation = clamp(acc, 0, QA)                 (CReLU)
//   .bin version 2: activation = clamp(acc, 0, QA)^2 / QA          (SCReLU, integer division like `//` in the trainer)
// The output layer accumulates in int64; narrow SIMD modes are enabled only when their intermediate bounds are safe.

std::string g_nnueError;  // reason of the last failed loadNNUE()

bool readLE16(std::istream& f, int16_t& value) {
    unsigned char bytes[2];
    f.read((char*)bytes, sizeof bytes);
    if (!f) return false;
    const uint16_t raw = (uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8);
    value = (int16_t)(raw < 0x8000 ? raw : (int32_t)raw - 0x10000);
    return true;
}

bool readLE32(std::istream& f, int32_t& value) {
    unsigned char bytes[4];
    f.read((char*)bytes, sizeof bytes);
    if (!f) return false;
    const uint32_t raw = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
                         ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    value = raw < 0x80000000U ? (int32_t)raw : (int32_t)((int64_t)raw - 0x100000000LL);
    return true;
}

template <class Vec>
bool readLE16Vector(std::istream& f, Vec& values, size_t count) {
    values.resize(count);
    for (size_t i = 0; i < count; i++)
        if (!readLE16(f, values[i])) return false;
    return true;
}

bool loadNNUE768(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { g_nnueError = "cannot open file"; return false; }
    char magic[8];
    int32_t hdr[7];
    f.read(magic, sizeof magic);
    for (int32_t& value : hdr)
        if (!readLE32(f, value)) { g_nnueError = "truncated header"; return false; }
    if (!f || std::memcmp(magic, "NNUE768\0", sizeof magic) != 0) {
        g_nnueError = "bad NNUE768 magic";
        return false;
    }
    if (hdr[0] != 1 || hdr[1] != 512 || hdr[2] != 32 || hdr[3] != 32 ||
        hdr[4] != NN_QA || hdr[5] != 64 || hdr[6] != 400) {
        g_nnueError = "unsupported NNUE768 dimensions or quantisation constants";
        return false;
    }
    const std::streamoff expected = 8 + 7 * 4 +
        2LL * (768 * 512 + 512) + 32LL * 1024 + 4LL * 32 +
        32LL * 32 + 4LL * 32 + 32 + 4;
    f.seekg(0, std::ios::end);
    if (f.tellg() != expected) { g_nnueError = "unexpected NNUE768 file size"; return false; }
    f.seekg(8 + 7 * 4, std::ios::beg);

    NNUE768 n;
    n.ftW.resize(768 * 512);
    n.ftB.resize(512);
    n.l1W.resize(32 * 1024);
    n.l1B.resize(32);
    n.l2W.resize(32 * 32);
    n.l2B.resize(32);
    n.outW.resize(32);
    if (!readLE16Vector(f, n.ftW, n.ftW.size()) ||
        !readLE16Vector(f, n.ftB, n.ftB.size())) {
        g_nnueError = "truncated NNUE768 feature weights";
        return false;
    }
    auto readBytes = [&](std::vector<int8_t>& values) {
        f.read(reinterpret_cast<char*>(values.data()), (std::streamsize)values.size());
        return (bool)f;
    };
    auto readBiases = [&](std::vector<int32_t>& values) {
        for (int32_t& value : values)
            if (!readLE32(f, value)) return false;
        return true;
    };
    if (!readBytes(n.l1W) || !readBiases(n.l1B) ||
        !readBytes(n.l2W) || !readBiases(n.l2B) ||
        !readBytes(n.outW) || !readLE32(f, n.outB) ||
        f.peek() != std::char_traits<char>::eof()) {
        g_nnueError = "truncated or malformed NNUE768 weights";
        return false;
    }

    g_nnue768 = std::move(n);
    g_nnue = NNUE();
    g_bucketedNNUE = BucketedNNUE();
    g_hkp64 = HKP64NNUE();
    g_useBucketedNNUE = false;
    g_useNNUE768 = true;
    g_useHKP64 = false;
    g_useNNUE = true;
    g_nnGen++;
    g_nnueInfo = "NNUE loaded: " + path + " (hidden 512, NNUE768 layers 32/32)";
    g_nnueError.clear();
    return true;
}

bool loadHKP64NNUE(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { g_nnueError = "cannot open file"; return false; }
    char magic[8];
    int32_t hdr[9];
    f.read(magic, sizeof magic);
    for (int32_t& v : hdr)
        if (!readLE32(f, v)) { g_nnueError = "truncated HKP64_4L header"; return false; }
    if (!f || std::memcmp(magic, "HKP64_4L", 8) != 0) {
        g_nnueError = "bad HKP64_4L magic";
        return false;
    }
    if (hdr[0] != 1 || hdr[1] != 256 || hdr[2] != 32 || hdr[3] != 32 ||
        hdr[4] != 1024 || hdr[5] != 1024 || hdr[6] != 1024 || hdr[7] != 1024 || hdr[8] < 50 || hdr[8] > 1000) {
        g_nnueError = "unsupported HKP64_4L dimensions or quantisation constants";
        return false;
    }
    const std::streamoff expected = 8 + 9 * 4 +
        2LL * (40960LL * 256 + 256 + 32 * 512 + 32 * 32) +
        4LL * (32 + 32 + 32 + 1);
    f.seekg(0, std::ios::end);
    if (f.tellg() != expected) { g_nnueError = "unexpected HKP64_4L file size"; return false; }
    f.seekg(8 + 9 * 4, std::ios::beg);

    HKP64NNUE n;
    n.h = hdr[1]; n.l1 = hdr[2]; n.l2 = hdr[3];
    n.qa = hdr[4]; n.qb1 = hdr[5]; n.qb2 = hdr[6]; n.qo = hdr[7]; n.scale = hdr[8];
    auto readLE32Vec = [&](std::vector<int32_t>& vec, size_t cnt) {
        vec.resize(cnt);
        for (size_t i = 0; i < cnt; i++)
            if (!readLE32(f, vec[i])) return false;
        return true;
    };
    if (!readLE16Vector(f, n.ftW, 40960ULL * 256) ||
        !readLE16Vector(f, n.ftB, 256) ||
        !readLE16Vector(f, n.l1W, 32 * 512) ||
        !readLE32Vec(n.l1B, 32) ||
        !readLE16Vector(f, n.l2W, 32 * 32) ||
        !readLE32Vec(n.l2B, 32) ||
        !readLE32Vec(n.outW, 32) ||
        !readLE32(f, n.outB) ||
        f.peek() != std::char_traits<char>::eof()) {
        g_nnueError = "truncated or malformed HKP64_4L weights";
        return false;
    }
    g_hkp64 = std::move(n);
    g_nnue = NNUE();
    g_bucketedNNUE = BucketedNNUE();
    g_nnue768 = NNUE768();
    g_useBucketedNNUE = false;
    g_useNNUE768 = false;
    g_useHKP64 = true;
    g_useNNUE = true;
    g_nnGen++;
    g_nnueInfo = "NNUE loaded: " + path + " (HalfKP64 4L 256x2->32->32->1, scale " + std::to_string(g_hkp64.scale) + ")";
    g_nnueError.clear();
    return true;
}

bool loadBucketedNNUEStream(std::istream& f, std::streamoff fileSize, BucketedNNUE& loaded) {
    char magic[8];
    f.read(magic, sizeof magic);
    if (!f) { g_nnueError = "truncated magic"; return false; }
    const bool isV1 = (std::memcmp(magic, "LCNNUE01", 8) == 0);
    const bool isV2 = (std::memcmp(magic, "LCNNUE02", 8) == 0);
    if (!isV1 && !isV2) {
        g_nnueError = "bad LCNNUE magic";
        return false;
    }
    int32_t hdr[7] = {};
    const int hdrLen = isV2 ? 7 : 6;
    for (int i = 0; i < hdrLen; i++)
        if (!readLE32(f, hdr[i])) { g_nnueError = "truncated header"; return false; }
    const int kb = hdr[0];
    const int threatInputs = isV2 ? hdr[1] : 0;
    const int h = isV2 ? hdr[2] : hdr[1];
    const int ob = isV2 ? hdr[3] : hdr[2];
    const int qa = isV2 ? hdr[4] : hdr[3];
    const int qb = isV2 ? hdr[5] : hdr[4];
    const int scale = isV2 ? hdr[6] : hdr[5];
    if ((kb != 8 && kb != 16) || (isV2 && threatInputs != 9216) || h < 1 || h > NN_MAXH ||
        ob != NN_OUTPUT_BUCKETS || qa != NN_QA || qb != 64 || scale != 400) {
        g_nnueError = "unsupported LCNNUE dimensions or quantisation constants";
        return false;
    }
    const std::streamoff expected = 8 + hdrLen * 4 +
        2LL * ((int64_t)kb * 768 * h + (int64_t)threatInputs * h + h + (int64_t)NN_OUTPUT_BUCKETS * 2 * h) +
        4LL * NN_OUTPUT_BUCKETS;
    if (fileSize != expected) { g_nnueError = "unexpected file size"; return false; }

    BucketedNNUE n;
    n.kingBuckets = kb; n.threatInputs = threatInputs; n.h = h; n.qa = qa; n.qb = qb; n.scale = scale;
    if (!readLE16Vector(f, n.w1, (size_t)kb * 768 * h) ||
        (threatInputs > 0 && !readLE16Vector(f, n.wThreat, (size_t)threatInputs * h)) ||
        !readLE16Vector(f, n.b1, h) ||
        !readLE16Vector(f, n.outW, (size_t)NN_OUTPUT_BUCKETS * 2 * h)) {
        g_nnueError = "truncated weights";
        return false;
    }
    n.outBias.resize(NN_OUTPUT_BUCKETS);
    for (int32_t& value : n.outBias)
        if (!readLE32(f, value)) { g_nnueError = "truncated output biases"; return false; }
    if (f.peek() != std::char_traits<char>::eof()) { g_nnueError = "unexpected trailing data"; return false; }

    n.int16Safe = (h % 16 == 0) && (n.threatInputs == 0);
    if (n.int16Safe) {
        std::vector<int16_t> col(768);
        for (int b = 0; b < kb && n.int16Safe; b++) {
            for (int i = 0; i < h; i++) {
                for (int ft = 0; ft < 768; ft++)
                    col[ft] = n.w1[((size_t)b * 768 + ft) * h + i];
                std::nth_element(col.begin(), col.begin() + 32, col.end());
                int32_t minSum = n.b1[i];
                for (int k = 0; k < 32; k++) if (col[k] < 0) minSum += col[k];
                std::nth_element(col.begin(), col.end() - 32, col.end());
                int32_t maxSum = n.b1[i];
                for (int k = 768 - 32; k < 768; k++) if (col[k] > 0) maxSum += col[k];
                if (minSum < INT16_MIN || maxSum > INT16_MAX) {
                    n.int16Safe = false;
                    break;
                }
            }
        }
    }
    for (int ob = 0; ob < NN_OUTPUT_BUCKETS; ob++) {
        int64_t sumAbs = 0;
        int64_t sumWeights = 0;
        int maxOw = 0;
        const int16_t* ow = n.outW.data() + (size_t)ob * 2 * h;
        for (int j = 0; j < 2 * h; j++) {
            int a = std::abs((int)ow[j]);
            if (a > maxOw) maxOw = a;
            sumAbs += a;
            sumWeights += ow[j];
        }
        n.outWideBias[ob] = 32768LL * sumWeights;
        if (n.int16Safe && maxOw <= 128 &&
            (int64_t)n.qa * n.qa * sumAbs <= INT32_MAX) {
            n.simdOutMode[ob] = 1;
        } else if (n.int16Safe && g_hasAVX2 && h % 16 == 0 && maxOw <= INT16_MAX &&
                   2LL * ((h + 31) / 32) * 32768LL * maxOw <= INT32_MAX) {
            n.simdOutMode[ob] = 3;
        } else if (n.int16Safe && h % 8 == 0 && g_hasAVX2) {
            n.simdOutMode[ob] = 2;
        } else {
            n.simdOutMode[ob] = 0;
        }
    }

    loaded = std::move(n);
    g_nnueError.clear();
    return true;
}

void activateBucketedNNUE(BucketedNNUE&& loaded, const std::string& label) {
    g_bucketedNNUE = std::move(loaded);
    g_nnue = NNUE();
    g_hkp64 = HKP64NNUE();
    g_useBucketedNNUE = true;
    g_useNNUE768 = false;
    g_useHKP64 = false;
    g_useNNUE = true;
    g_nnGen++;
    int nFast = 0, nShift = 0, nWide = 0, nScalar = 0;
    for (int ob = 0; ob < NN_OUTPUT_BUCKETS; ob++) {
        if (g_bucketedNNUE.simdOutMode[ob] == 1) nFast++;
        else if (g_bucketedNNUE.simdOutMode[ob] == 3) nShift++;
        else if (g_bucketedNNUE.simdOutMode[ob] == 2) nWide++;
        else nScalar++;
    }
    g_nnueInfo = "NNUE loaded: " + label + " (kb=" + std::to_string(g_bucketedNNUE.kingBuckets) +
                 ", h=" + std::to_string(g_bucketedNNUE.h) +
                 ", int16=" + std::to_string(g_bucketedNNUE.int16Safe ? 1 : 0) +
                 ", outSIMD=fast" + std::to_string(nFast) + "/shift" + std::to_string(nShift) +
                 "/wide" + std::to_string(nWide) + "/scalar" + std::to_string(nScalar) + ")";
    g_nnueError.clear();
}

bool loadBucketedNNUE(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { g_nnueError = "cannot open file"; return false; }
    const std::streamoff fileSize = f.tellg();
    f.seekg(0, std::ios::beg);
    BucketedNNUE loaded;
    if (!loadBucketedNNUEStream(f, fileSize, loaded)) return false;
    activateBucketedNNUE(std::move(loaded), path);
    return true;
}

#ifdef EMBED_NNUE
#if defined(__APPLE__)
#define BIT_ASM_SYM(s) "_" #s
#else
#define BIT_ASM_SYM(s) #s
#endif
extern "C" {
    extern const unsigned char g_embedded_nnue_start[];
    extern const unsigned char g_embedded_nnue_end[];
}
__asm__(
#ifdef _WIN32
    ".section .rdata,\"dr\"\n"
#else
    ".section .rodata\n"
#endif
    ".balign 16\n"
    ".global " BIT_ASM_SYM(g_embedded_nnue_start) "\n"
    BIT_ASM_SYM(g_embedded_nnue_start) ":\n"
    ".incbin \"models/nnue_v6_16hm_h1024_800sb.bin\"\n"
    ".global " BIT_ASM_SYM(g_embedded_nnue_end) "\n"
    BIT_ASM_SYM(g_embedded_nnue_end) ":\n"
    ".text\n"
);

struct MemBuf : std::streambuf {
    MemBuf(const char* begin, const char* end) {
        char* p = const_cast<char*>(begin);
        setg(p, p, const_cast<char*>(end));
    }
};

bool loadEmbeddedNNUE() {
    const char* begin = reinterpret_cast<const char*>(g_embedded_nnue_start);
    const char* end = reinterpret_cast<const char*>(g_embedded_nnue_end);
    if (end <= begin) { g_nnueError = "empty embedded NNUE"; return false; }
    MemBuf mb(begin, end);
    std::istream is(&mb);
    BucketedNNUE loaded;
    if (!loadBucketedNNUEStream(is, static_cast<std::streamoff>(end - begin), loaded)) return false;
    activateBucketedNNUE(std::move(loaded), "embedded (models/nnue_v6_16hm_h1024_800sb.bin)");
    return true;
}
#endif

bool loadNNUE(const std::string& path) {
    g_nnueError.clear();
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) { g_nnueError = "cannot open file"; return false; }
        char magic[8] = {};
        probe.read(magic, sizeof magic);
        if (g_useBucketedNNUE2 && std::memcmp(magic, "LCNNUE01", sizeof magic) != 0) {
            g_nnueError = "EvalFile2 requires the primary EvalFile to use LCNNUE01";
            return false;
        }
        if (probe.gcount() == (std::streamsize)sizeof magic) {
            if (std::memcmp(magic, "LCNNUE01", sizeof magic) == 0 ||
                std::memcmp(magic, "LCNNUE02", sizeof magic) == 0)
                return loadBucketedNNUE(path);
            if (std::memcmp(magic, "NNUE768\0", sizeof magic) == 0)
                return loadNNUE768(path);
            if (std::memcmp(magic, "HKP64_4L", sizeof magic) == 0)
                return loadHKP64NNUE(path);
        }
    }
    auto fail = [&](const char* why) { g_nnueError = why; return false; };
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail("cannot open file");
    char magic[4];
    int32_t hdr[5];
    f.read(magic, 4);
    f.read((char*)hdr, sizeof hdr);
    if (!f || std::memcmp(magic, "BCNN", 4) != 0) return fail("bad magic");
    if (hdr[0] != 1 && hdr[0] != 2) return fail("unsupported BCNN version (expected 1 = CReLU or 2 = SCReLU)");
    if (hdr[1] < 1 || hdr[1] > NN_MAXH) return fail("hidden size out of range");
    if (hdr[2] != NN_QA || hdr[3] != 64 || hdr[4] != 400) return fail("unsupported quantisation constants");
    const std::streamoff expected = 4 + sizeof hdr + 2 * (768LL * hdr[1] + hdr[1] + 2LL * hdr[1]) + 4;
    f.seekg(0, std::ios::end);
    if (f.tellg() != expected) return fail("unexpected file size");
    f.seekg(4 + sizeof hdr, std::ios::beg);
    NNUE n;
    n.version = hdr[0];
    n.h = hdr[1]; n.qa = hdr[2]; n.qb = hdr[3]; n.scale = hdr[4];
    n.w1.resize((size_t)768 * n.h); n.b1.resize(n.h); n.w2.resize((size_t)2 * n.h);
    f.read((char*)n.w1.data(), n.w1.size() * 2);
    f.read((char*)n.b1.data(), n.b1.size() * 2);
    f.read((char*)n.w2.data(), n.w2.size() * 2);
    f.read((char*)&n.b2, 4);
    if (!f) return fail("truncated file");
    // Overflow guards, so the int16 accumulators and the int32 dot product can never wrap for ANY file:
    //  * output layer: every activation is in [0, QA], hence |sum| <= QA * sum|w2| must fit an int32 (with b2);
    //  * accumulators: at most 32 pieces per side, so |b1| + 32 * max|w1| per hidden unit must fit an int16.
    int64_t w2abs = 0;
    for (int16_t w : n.w2) w2abs += std::abs((int)w);
    if ((int64_t)NN_QA * w2abs + std::abs((int64_t)n.b2) > INT32_MAX) return fail("output weights too large (int32 overflow risk)");
    for (int i = 0; i < n.h; i++) {
        int mx = 0;
        for (int ft = 0; ft < 768; ft++) mx = std::max(mx, std::abs((int)n.w1[(size_t)ft * n.h + i]));
        if (std::abs((int)n.b1[i]) + 32 * mx > INT16_MAX) return fail("feature weights too large (int16 accumulator overflow risk)");
    }
    g_nnue = std::move(n);
    g_bucketedNNUE = BucketedNNUE();
    g_hkp64 = HKP64NNUE();
    g_useBucketedNNUE = false;
    g_useNNUE768 = false;
    g_useHKP64 = false;
    g_useNNUE = true;
    g_nnGen++;
    g_nnueInfo = "NNUE loaded: " + path + " (hidden " + std::to_string(g_nnue.h) + ", " +
                 (g_nnue.version == 2 ? "SCReLU" : "CReLU") + ")";
    return true;
}

bool loadSecondNNUE(const std::string& path) {
    auto disable = [&]() {
        g_bucketedNNUE2 = BucketedNNUE();
        g_useBucketedNNUE2 = false;
        g_nnGen++;
    };
    if (path.empty() || path == "<empty>") {
        disable();
        g_nnueInfo2 = "NNUE2 disabled (single-network evaluation)";
        g_nnueError.clear();
        return true;
    }
    if (!g_useBucketedNNUE) {
        disable();
        g_nnueError = "EvalFile2 requires a primary LCNNUE01 network";
        return false;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        disable();
        g_nnueError = "cannot open file";
        return false;
    }
    const std::streamoff fileSize = f.tellg();
    f.seekg(0, std::ios::beg);
    BucketedNNUE loaded;
    if (!loadBucketedNNUEStream(f, fileSize, loaded)) {
        const std::string error = g_nnueError;
        disable();
        g_nnueError = error;
        return false;
    }
    g_bucketedNNUE2 = std::move(loaded);
    g_useBucketedNNUE2 = true;
    g_nnGen++;
    g_nnueInfo2 = "NNUE2 loaded: " + path + " (king buckets " +
                  std::to_string(g_bucketedNNUE2.kingBuckets) + ", hidden " +
                  std::to_string(g_bucketedNNUE2.h) + ")";
    g_nnueError.clear();
    return true;
}

// Dot product of one perspective's activations with its half of the output weights; int32, auto-vectorised.
template <bool SCReLU>
inline int32_t nnueDot(const int16_t* __restrict acc, const int16_t* __restrict w, int h) {
    int32_t sum = 0;
    for (int i = 0; i < h; i++) {
        const int32_t x = acc[i];
        const int32_t u = x < 0 ? 0 : (x > NN_QA ? NN_QA : x);
        const int32_t a = SCReLU ? (u * u) / NN_QA : u;  // u*u >= 0, so truncation == the trainer's floor division
        sum += a * (int32_t)w[i];
    }
    return sum;
}

// Output layer, shared by the incremental and the from-scratch paths. `us` = side to move's accumulator.
// Truncating division (toward zero) matches np.trunc in the trainer.
inline int nnueOut(const int16_t* us, const int16_t* them) {
    const NNUE& n = g_nnue;
    const int h = n.h;
    const int16_t* w2 = n.w2.data();
    int32_t dot;  // |dot| <= QA * sum|w2| < 2^31, guaranteed by loadNNUE
    if (n.version == 2) dot = nnueDot<true>(us, w2, h) + nnueDot<true>(them, w2 + h, h);
    else                dot = nnueDot<false>(us, w2, h) + nnueDot<false>(them, w2 + h, h);
    const int64_t out = (int64_t)dot + n.b2;
    const int64_t cp = out * n.scale / ((int64_t)n.qa * n.qb);
    return (int)std::min<int64_t>(std::max<int64_t>(cp, -20000), 20000);
}

inline void kingBucketInfo(const Board& b, int persp, int& bucket, bool& mirror, int numBuckets = 8) {
    static constexpr int kingBucketTable8[32] = {
        0, 1, 2, 3, 4, 4, 5, 5,
        6, 6, 7, 7, 6, 6, 7, 7,
        6, 6, 7, 7, 6, 6, 7, 7,
        6, 6, 7, 7, 6, 6, 7, 7
    };
    static constexpr int kingBucketTable16[32] = {
         0,  1,  2,  3,
         4,  5,  6,  7,
         8,  8,  9,  9,
        10, 10, 11, 11,
        12, 12, 13, 13,
        12, 12, 13, 13,
        14, 14, 15, 15,
        14, 14, 15, 15
    };
    int kingSq = lsb(b.pc[persp][KING]);
    if (persp == BLACK) kingSq ^= 56;
    mirror = (kingSq & 7) >= 4;
    if (mirror) kingSq ^= 7;
    const int idx = (kingSq / 8) * 4 + (kingSq & 7);
    bucket = (numBuckets == 16) ? kingBucketTable16[idx] : kingBucketTable8[idx];
}

inline size_t bucketedIdx(int bucket, bool mirror, int color, int piece, int sq, int persp) {
    if (persp == BLACK) sq ^= 56;
    if (mirror) sq ^= 7;
    const int relativePiece = (color == persp ? 0 : 6) + piece;
    return (size_t)bucket * 768 + relativePiece * 64 + sq;
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX2__)
#define BITCHESS_AVX2_ATTR
#define BITCHESS_HAS_AVX2 true
#else
#if defined(__GNUC__) || defined(__clang__)
#define BITCHESS_AVX2_ATTR __attribute__((target("avx2")))
#else
#define BITCHESS_AVX2_ATTR
#endif
#define BITCHESS_HAS_AVX2 g_hasAVX2
#endif

BITCHESS_AVX2_ATTR
inline int64_t hsum256_i32_to_i64(__m256i v) {
    alignas(32) int32_t tmp[8];
    _mm256_store_si256((__m256i*)tmp, v);
    return (int64_t)tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

BITCHESS_AVX2_ATTR
inline int64_t bucketedDotAVX2(const int16_t* __restrict us, const int16_t* __restrict them,
                               const int16_t* __restrict wUs, const int16_t* __restrict wThem, int h) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(NN_QA);
    __m256i sum0 = zero, sum1 = zero, sum2 = zero, sum3 = zero;
    int i = 0;
    for (; i + 32 <= h; i += 32) {
        __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(us + i)), zero), qa);
        __m256i u1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(us + i + 16)), zero), qa);
        __m256i wu0 = _mm256_loadu_si256((const __m256i*)(wUs + i));
        __m256i wu1 = _mm256_loadu_si256((const __m256i*)(wUs + i + 16));
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_mullo_epi16(u0, wu0), u0));
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_mullo_epi16(u1, wu1), u1));

        __m256i t0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(them + i)), zero), qa);
        __m256i t1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(them + i + 16)), zero), qa);
        __m256i wt0 = _mm256_loadu_si256((const __m256i*)(wThem + i));
        __m256i wt1 = _mm256_loadu_si256((const __m256i*)(wThem + i + 16));
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_mullo_epi16(t0, wt0), t0));
        sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_mullo_epi16(t1, wt1), t1));
    }
    for (; i < h; i += 16) {
        __m256i u = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(us + i)), zero), qa);
        __m256i wu = _mm256_loadu_si256((const __m256i*)(wUs + i));
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_mullo_epi16(u, wu), u));

        __m256i t = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(them + i)), zero), qa);
        __m256i wt = _mm256_loadu_si256((const __m256i*)(wThem + i));
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_mullo_epi16(t, wt), t));
    }
    return hsum256_i32_to_i64(_mm256_add_epi32(sum0, sum1)) +
           hsum256_i32_to_i64(_mm256_add_epi32(sum2, sum3));
}

BITCHESS_AVX2_ATTR
inline int64_t bucketedDotAVX2Shift(const int16_t* __restrict us, const int16_t* __restrict them,
                                    const int16_t* __restrict wUs, const int16_t* __restrict wThem, int h) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(NN_QA);
    // Offset unsigned squared activations into signed lanes; outWideBias restores the offset.
    const __m256i signFlip = _mm256_set1_epi16(static_cast<int16_t>(-32768));
    __m256i sum0 = zero, sum1 = zero, sum2 = zero, sum3 = zero;
    int i = 0;
    for (; i + 32 <= h; i += 32) {
        __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(us + i)), zero), qa);
        __m256i u1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(us + i + 16)), zero), qa);
        u0 = _mm256_xor_si256(_mm256_mullo_epi16(u0, u0), signFlip);
        u1 = _mm256_xor_si256(_mm256_mullo_epi16(u1, u1), signFlip);
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(u0, _mm256_loadu_si256((const __m256i*)(wUs + i))));
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(u1, _mm256_loadu_si256((const __m256i*)(wUs + i + 16))));

        __m256i t0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(them + i)), zero), qa);
        __m256i t1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(them + i + 16)), zero), qa);
        t0 = _mm256_xor_si256(_mm256_mullo_epi16(t0, t0), signFlip);
        t1 = _mm256_xor_si256(_mm256_mullo_epi16(t1, t1), signFlip);
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(t0, _mm256_loadu_si256((const __m256i*)(wThem + i))));
        sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(t1, _mm256_loadu_si256((const __m256i*)(wThem + i + 16))));
    }
    for (; i < h; i += 16) {
        __m256i u = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(us + i)), zero), qa);
        u = _mm256_xor_si256(_mm256_mullo_epi16(u, u), signFlip);
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(u, _mm256_loadu_si256((const __m256i*)(wUs + i))));

        __m256i t = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)(them + i)), zero), qa);
        t = _mm256_xor_si256(_mm256_mullo_epi16(t, t), signFlip);
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(t, _mm256_loadu_si256((const __m256i*)(wThem + i))));
    }
    return hsum256_i32_to_i64(sum0) + hsum256_i32_to_i64(sum1) +
           hsum256_i32_to_i64(sum2) + hsum256_i32_to_i64(sum3);
}

BITCHESS_AVX2_ATTR
inline int64_t bucketedDotAVX2WideHalf(const int16_t* __restrict x, const int16_t* __restrict w, int h) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(NN_QA);
    __m256i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
    for (int i = 0; i < h; i += 16) {
        __m256i v = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(x + i)), zero), qa);
        __m256i v2 = _mm256_mullo_epi16(v, v);
        __m256i wv = _mm256_loadu_si256((const __m256i*)(w + i));
        __m256i v2Lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v2));
        __m256i v2Hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v2, 1));
        __m256i wLo  = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(wv));
        __m256i wHi  = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(wv, 1));
        s0 = _mm256_add_epi64(s0, _mm256_mul_epi32(v2Lo, wLo));
        s1 = _mm256_add_epi64(s1, _mm256_mul_epi32(_mm256_srli_epi64(v2Lo, 32), _mm256_srli_epi64(wLo, 32)));
        s2 = _mm256_add_epi64(s2, _mm256_mul_epi32(v2Hi, wHi));
        s3 = _mm256_add_epi64(s3, _mm256_mul_epi32(_mm256_srli_epi64(v2Hi, 32), _mm256_srli_epi64(wHi, 32)));
    }
    __m256i s = _mm256_add_epi64(_mm256_add_epi64(s0, s1), _mm256_add_epi64(s2, s3));
    alignas(32) int64_t tmp[4];
    _mm256_store_si256((__m256i*)tmp, s);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3];
}

BITCHESS_AVX2_ATTR
inline int64_t bucketedDotAVX2Wide(const int16_t* __restrict us, const int16_t* __restrict them,
                                   const int16_t* __restrict wUs, const int16_t* __restrict wThem, int h) {
    return bucketedDotAVX2WideHalf(us, wUs, h) + bucketedDotAVX2WideHalf(them, wThem, h);
}

inline int64_t bucketedDotSSE2(const int16_t* __restrict us, const int16_t* __restrict them,
                               const int16_t* __restrict wUs, const int16_t* __restrict wThem, int h) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i qa = _mm_set1_epi16(NN_QA);
    __m128i sum0 = zero, sum1 = zero;
    for (int i = 0; i < h; i += 8) {
        __m128i u = _mm_min_epi16(_mm_max_epi16(_mm_load_si128((const __m128i*)(us + i)), zero), qa);
        __m128i wu = _mm_loadu_si128((const __m128i*)(wUs + i));
        sum0 = _mm_add_epi32(sum0, _mm_madd_epi16(_mm_mullo_epi16(u, wu), u));

        __m128i t = _mm_min_epi16(_mm_max_epi16(_mm_load_si128((const __m128i*)(them + i)), zero), qa);
        __m128i wt = _mm_loadu_si128((const __m128i*)(wThem + i));
        sum1 = _mm_add_epi32(sum1, _mm_madd_epi16(_mm_mullo_epi16(t, wt), t));
    }
    alignas(16) int32_t a[4], b[4];
    _mm_store_si128((__m128i*)a, sum0);
    _mm_store_si128((__m128i*)b, sum1);
    return (int64_t)a[0] + a[1] + a[2] + a[3] + b[0] + b[1] + b[2] + b[3];
}

BITCHESS_AVX2_ATTR
inline void accFusedAVX2_11(const int16_t* __restrict src, int16_t* __restrict dst,
                            const int16_t* __restrict a0, const int16_t* __restrict s0, int h) {
    int i = 0;
    for (; i + 128 <= h; i += 128) {
        if (i + 128 < h) {
            _mm_prefetch((const char*)(a0 + i + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(a0 + i + 192), _MM_HINT_T0);
            _mm_prefetch((const char*)(s0 + i + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(s0 + i + 192), _MM_HINT_T0);
        }
        __m256i v0 = _mm256_load_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_load_si256((const __m256i*)(src + i + 16));
        __m256i v2 = _mm256_load_si256((const __m256i*)(src + i + 32));
        __m256i v3 = _mm256_load_si256((const __m256i*)(src + i + 48));
        __m256i v4 = _mm256_load_si256((const __m256i*)(src + i + 64));
        __m256i v5 = _mm256_load_si256((const __m256i*)(src + i + 80));
        __m256i v6 = _mm256_load_si256((const __m256i*)(src + i + 96));
        __m256i v7 = _mm256_load_si256((const __m256i*)(src + i + 112));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(a0 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(a0 + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_loadu_si256((const __m256i*)(a0 + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_loadu_si256((const __m256i*)(a0 + i + 48)));
        v4 = _mm256_add_epi16(v4, _mm256_loadu_si256((const __m256i*)(a0 + i + 64)));
        v5 = _mm256_add_epi16(v5, _mm256_loadu_si256((const __m256i*)(a0 + i + 80)));
        v6 = _mm256_add_epi16(v6, _mm256_loadu_si256((const __m256i*)(a0 + i + 96)));
        v7 = _mm256_add_epi16(v7, _mm256_loadu_si256((const __m256i*)(a0 + i + 112)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(s0 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(s0 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256((const __m256i*)(s0 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256((const __m256i*)(s0 + i + 48)));
        v4 = _mm256_sub_epi16(v4, _mm256_loadu_si256((const __m256i*)(s0 + i + 64)));
        v5 = _mm256_sub_epi16(v5, _mm256_loadu_si256((const __m256i*)(s0 + i + 80)));
        v6 = _mm256_sub_epi16(v6, _mm256_loadu_si256((const __m256i*)(s0 + i + 96)));
        v7 = _mm256_sub_epi16(v7, _mm256_loadu_si256((const __m256i*)(s0 + i + 112)));
        _mm256_store_si256((__m256i*)(dst + i), v0);
        _mm256_store_si256((__m256i*)(dst + i + 16), v1);
        _mm256_store_si256((__m256i*)(dst + i + 32), v2);
        _mm256_store_si256((__m256i*)(dst + i + 48), v3);
        _mm256_store_si256((__m256i*)(dst + i + 64), v4);
        _mm256_store_si256((__m256i*)(dst + i + 80), v5);
        _mm256_store_si256((__m256i*)(dst + i + 96), v6);
        _mm256_store_si256((__m256i*)(dst + i + 112), v7);
    }
    for (; i < h; i += 16) {
        __m256i v = _mm256_load_si256((const __m256i*)(src + i));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(a0 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(s0 + i)));
        _mm256_store_si256((__m256i*)(dst + i), v);
    }
}

BITCHESS_AVX2_ATTR
inline void accFusedAVX2_12(const int16_t* __restrict src, int16_t* __restrict dst,
                            const int16_t* __restrict a0, const int16_t* __restrict s0, const int16_t* __restrict s1, int h) {
    int i = 0;
    for (; i + 128 <= h; i += 128) {
        if (i + 128 < h) {
            _mm_prefetch((const char*)(a0 + i + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(s0 + i + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(s1 + i + 128), _MM_HINT_T0);
        }
        __m256i v0 = _mm256_load_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_load_si256((const __m256i*)(src + i + 16));
        __m256i v2 = _mm256_load_si256((const __m256i*)(src + i + 32));
        __m256i v3 = _mm256_load_si256((const __m256i*)(src + i + 48));
        __m256i v4 = _mm256_load_si256((const __m256i*)(src + i + 64));
        __m256i v5 = _mm256_load_si256((const __m256i*)(src + i + 80));
        __m256i v6 = _mm256_load_si256((const __m256i*)(src + i + 96));
        __m256i v7 = _mm256_load_si256((const __m256i*)(src + i + 112));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(a0 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(a0 + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_loadu_si256((const __m256i*)(a0 + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_loadu_si256((const __m256i*)(a0 + i + 48)));
        v4 = _mm256_add_epi16(v4, _mm256_loadu_si256((const __m256i*)(a0 + i + 64)));
        v5 = _mm256_add_epi16(v5, _mm256_loadu_si256((const __m256i*)(a0 + i + 80)));
        v6 = _mm256_add_epi16(v6, _mm256_loadu_si256((const __m256i*)(a0 + i + 96)));
        v7 = _mm256_add_epi16(v7, _mm256_loadu_si256((const __m256i*)(a0 + i + 112)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(s0 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(s0 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256((const __m256i*)(s0 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256((const __m256i*)(s0 + i + 48)));
        v4 = _mm256_sub_epi16(v4, _mm256_loadu_si256((const __m256i*)(s0 + i + 64)));
        v5 = _mm256_sub_epi16(v5, _mm256_loadu_si256((const __m256i*)(s0 + i + 80)));
        v6 = _mm256_sub_epi16(v6, _mm256_loadu_si256((const __m256i*)(s0 + i + 96)));
        v7 = _mm256_sub_epi16(v7, _mm256_loadu_si256((const __m256i*)(s0 + i + 112)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(s1 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(s1 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256((const __m256i*)(s1 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256((const __m256i*)(s1 + i + 48)));
        v4 = _mm256_sub_epi16(v4, _mm256_loadu_si256((const __m256i*)(s1 + i + 64)));
        v5 = _mm256_sub_epi16(v5, _mm256_loadu_si256((const __m256i*)(s1 + i + 80)));
        v6 = _mm256_sub_epi16(v6, _mm256_loadu_si256((const __m256i*)(s1 + i + 96)));
        v7 = _mm256_sub_epi16(v7, _mm256_loadu_si256((const __m256i*)(s1 + i + 112)));
        _mm256_store_si256((__m256i*)(dst + i), v0);
        _mm256_store_si256((__m256i*)(dst + i + 16), v1);
        _mm256_store_si256((__m256i*)(dst + i + 32), v2);
        _mm256_store_si256((__m256i*)(dst + i + 48), v3);
        _mm256_store_si256((__m256i*)(dst + i + 64), v4);
        _mm256_store_si256((__m256i*)(dst + i + 80), v5);
        _mm256_store_si256((__m256i*)(dst + i + 96), v6);
        _mm256_store_si256((__m256i*)(dst + i + 112), v7);
    }
    for (; i < h; i += 16) {
        __m256i v = _mm256_load_si256((const __m256i*)(src + i));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(a0 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(s0 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(s1 + i)));
        _mm256_store_si256((__m256i*)(dst + i), v);
    }
}

BITCHESS_AVX2_ATTR
inline void accFusedAVX2_22(const int16_t* __restrict src, int16_t* __restrict dst,
                            const int16_t* __restrict a0, const int16_t* __restrict a1,
                            const int16_t* __restrict s0, const int16_t* __restrict s1, int h) {
    int i = 0;
    for (; i + 128 <= h; i += 128) {
        if (i + 128 < h) {
            _mm_prefetch((const char*)(a0 + i + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(a1 + i + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(s0 + i + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(s1 + i + 128), _MM_HINT_T0);
        }
        __m256i v0 = _mm256_load_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_load_si256((const __m256i*)(src + i + 16));
        __m256i v2 = _mm256_load_si256((const __m256i*)(src + i + 32));
        __m256i v3 = _mm256_load_si256((const __m256i*)(src + i + 48));
        __m256i v4 = _mm256_load_si256((const __m256i*)(src + i + 64));
        __m256i v5 = _mm256_load_si256((const __m256i*)(src + i + 80));
        __m256i v6 = _mm256_load_si256((const __m256i*)(src + i + 96));
        __m256i v7 = _mm256_load_si256((const __m256i*)(src + i + 112));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(a0 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(a0 + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_loadu_si256((const __m256i*)(a0 + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_loadu_si256((const __m256i*)(a0 + i + 48)));
        v4 = _mm256_add_epi16(v4, _mm256_loadu_si256((const __m256i*)(a0 + i + 64)));
        v5 = _mm256_add_epi16(v5, _mm256_loadu_si256((const __m256i*)(a0 + i + 80)));
        v6 = _mm256_add_epi16(v6, _mm256_loadu_si256((const __m256i*)(a0 + i + 96)));
        v7 = _mm256_add_epi16(v7, _mm256_loadu_si256((const __m256i*)(a0 + i + 112)));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(a1 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(a1 + i + 16)));
        v2 = _mm256_add_epi16(v2, _mm256_loadu_si256((const __m256i*)(a1 + i + 32)));
        v3 = _mm256_add_epi16(v3, _mm256_loadu_si256((const __m256i*)(a1 + i + 48)));
        v4 = _mm256_add_epi16(v4, _mm256_loadu_si256((const __m256i*)(a1 + i + 64)));
        v5 = _mm256_add_epi16(v5, _mm256_loadu_si256((const __m256i*)(a1 + i + 80)));
        v6 = _mm256_add_epi16(v6, _mm256_loadu_si256((const __m256i*)(a1 + i + 96)));
        v7 = _mm256_add_epi16(v7, _mm256_loadu_si256((const __m256i*)(a1 + i + 112)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(s0 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(s0 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256((const __m256i*)(s0 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256((const __m256i*)(s0 + i + 48)));
        v4 = _mm256_sub_epi16(v4, _mm256_loadu_si256((const __m256i*)(s0 + i + 64)));
        v5 = _mm256_sub_epi16(v5, _mm256_loadu_si256((const __m256i*)(s0 + i + 80)));
        v6 = _mm256_sub_epi16(v6, _mm256_loadu_si256((const __m256i*)(s0 + i + 96)));
        v7 = _mm256_sub_epi16(v7, _mm256_loadu_si256((const __m256i*)(s0 + i + 112)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(s1 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(s1 + i + 16)));
        v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256((const __m256i*)(s1 + i + 32)));
        v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256((const __m256i*)(s1 + i + 48)));
        v4 = _mm256_sub_epi16(v4, _mm256_loadu_si256((const __m256i*)(s1 + i + 64)));
        v5 = _mm256_sub_epi16(v5, _mm256_loadu_si256((const __m256i*)(s1 + i + 80)));
        v6 = _mm256_sub_epi16(v6, _mm256_loadu_si256((const __m256i*)(s1 + i + 96)));
        v7 = _mm256_sub_epi16(v7, _mm256_loadu_si256((const __m256i*)(s1 + i + 112)));
        _mm256_store_si256((__m256i*)(dst + i), v0);
        _mm256_store_si256((__m256i*)(dst + i + 16), v1);
        _mm256_store_si256((__m256i*)(dst + i + 32), v2);
        _mm256_store_si256((__m256i*)(dst + i + 48), v3);
        _mm256_store_si256((__m256i*)(dst + i + 64), v4);
        _mm256_store_si256((__m256i*)(dst + i + 80), v5);
        _mm256_store_si256((__m256i*)(dst + i + 96), v6);
        _mm256_store_si256((__m256i*)(dst + i + 112), v7);
    }
    for (; i < h; i += 16) {
        __m256i v = _mm256_load_si256((const __m256i*)(src + i));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(a0 + i)));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(a1 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(s0 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(s1 + i)));
        _mm256_store_si256((__m256i*)(dst + i), v);
    }
}

BITCHESS_AVX2_ATTR
inline void finnyApplyAndCopyAVX2(int16_t* __restrict feV, int16_t* __restrict dst,
                                  const int16_t* const* addRows, int nAdd,
                                  const int16_t* const* subRows, int nSub, int h) {
    int i = 0;
    for (; i + 128 <= h; i += 128) {
        __m256i v0 = _mm256_load_si256((const __m256i*)(feV + i));
        __m256i v1 = _mm256_load_si256((const __m256i*)(feV + i + 16));
        __m256i v2 = _mm256_load_si256((const __m256i*)(feV + i + 32));
        __m256i v3 = _mm256_load_si256((const __m256i*)(feV + i + 48));
        __m256i v4 = _mm256_load_si256((const __m256i*)(feV + i + 64));
        __m256i v5 = _mm256_load_si256((const __m256i*)(feV + i + 80));
        __m256i v6 = _mm256_load_si256((const __m256i*)(feV + i + 96));
        __m256i v7 = _mm256_load_si256((const __m256i*)(feV + i + 112));
        for (int k = 0; k < nAdd; k++) {
            const int16_t* r = addRows[k] + i;
            if (i + 128 < h) _mm_prefetch((const char*)(r + 128), _MM_HINT_T0);
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(r)));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(r + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256((const __m256i*)(r + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256((const __m256i*)(r + 48)));
            v4 = _mm256_add_epi16(v4, _mm256_loadu_si256((const __m256i*)(r + 64)));
            v5 = _mm256_add_epi16(v5, _mm256_loadu_si256((const __m256i*)(r + 80)));
            v6 = _mm256_add_epi16(v6, _mm256_loadu_si256((const __m256i*)(r + 96)));
            v7 = _mm256_add_epi16(v7, _mm256_loadu_si256((const __m256i*)(r + 112)));
        }
        for (int k = 0; k < nSub; k++) {
            const int16_t* r = subRows[k] + i;
            if (i + 128 < h) _mm_prefetch((const char*)(r + 128), _MM_HINT_T0);
            v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(r)));
            v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(r + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256((const __m256i*)(r + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256((const __m256i*)(r + 48)));
            v4 = _mm256_sub_epi16(v4, _mm256_loadu_si256((const __m256i*)(r + 64)));
            v5 = _mm256_sub_epi16(v5, _mm256_loadu_si256((const __m256i*)(r + 80)));
            v6 = _mm256_sub_epi16(v6, _mm256_loadu_si256((const __m256i*)(r + 96)));
            v7 = _mm256_sub_epi16(v7, _mm256_loadu_si256((const __m256i*)(r + 112)));
        }
        _mm256_store_si256((__m256i*)(feV + i), v0);
        _mm256_store_si256((__m256i*)(feV + i + 16), v1);
        _mm256_store_si256((__m256i*)(feV + i + 32), v2);
        _mm256_store_si256((__m256i*)(feV + i + 48), v3);
        _mm256_store_si256((__m256i*)(feV + i + 64), v4);
        _mm256_store_si256((__m256i*)(feV + i + 80), v5);
        _mm256_store_si256((__m256i*)(feV + i + 96), v6);
        _mm256_store_si256((__m256i*)(feV + i + 112), v7);
        _mm256_store_si256((__m256i*)(dst + i), v0);
        _mm256_store_si256((__m256i*)(dst + i + 16), v1);
        _mm256_store_si256((__m256i*)(dst + i + 32), v2);
        _mm256_store_si256((__m256i*)(dst + i + 48), v3);
        _mm256_store_si256((__m256i*)(dst + i + 64), v4);
        _mm256_store_si256((__m256i*)(dst + i + 80), v5);
        _mm256_store_si256((__m256i*)(dst + i + 96), v6);
        _mm256_store_si256((__m256i*)(dst + i + 112), v7);
    }
    for (; i < h; i += 16) {
        __m256i v = _mm256_load_si256((const __m256i*)(feV + i));
        for (int k = 0; k < nAdd; k++) v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(addRows[k] + i)));
        for (int k = 0; k < nSub; k++) v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(subRows[k] + i)));
        _mm256_store_si256((__m256i*)(feV + i), v);
        _mm256_store_si256((__m256i*)(dst + i), v);
    }
}

BITCHESS_AVX2_ATTR
inline void accAddRowAVX2(int16_t* __restrict dst, const int16_t* __restrict row, int h) {
    int i = 0;
    for (; i + 64 <= h; i += 64) {
        _mm256_store_si256((__m256i*)(dst + i),      _mm256_add_epi16(_mm256_load_si256((const __m256i*)(dst + i)),      _mm256_loadu_si256((const __m256i*)(row + i))));
        _mm256_store_si256((__m256i*)(dst + i + 16), _mm256_add_epi16(_mm256_load_si256((const __m256i*)(dst + i + 16)), _mm256_loadu_si256((const __m256i*)(row + i + 16))));
        _mm256_store_si256((__m256i*)(dst + i + 32), _mm256_add_epi16(_mm256_load_si256((const __m256i*)(dst + i + 32)), _mm256_loadu_si256((const __m256i*)(row + i + 32))));
        _mm256_store_si256((__m256i*)(dst + i + 48), _mm256_add_epi16(_mm256_load_si256((const __m256i*)(dst + i + 48)), _mm256_loadu_si256((const __m256i*)(row + i + 48))));
    }
    for (; i < h; i += 16)
        _mm256_store_si256((__m256i*)(dst + i), _mm256_add_epi16(_mm256_load_si256((const __m256i*)(dst + i)), _mm256_loadu_si256((const __m256i*)(row + i))));
}

BITCHESS_AVX2_ATTR
inline void accSubRowAVX2(int16_t* __restrict dst, const int16_t* __restrict row, int h) {
    int i = 0;
    for (; i + 64 <= h; i += 64) {
        _mm256_store_si256((__m256i*)(dst + i),      _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(dst + i)),      _mm256_loadu_si256((const __m256i*)(row + i))));
        _mm256_store_si256((__m256i*)(dst + i + 16), _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(dst + i + 16)), _mm256_loadu_si256((const __m256i*)(row + i + 16))));
        _mm256_store_si256((__m256i*)(dst + i + 32), _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(dst + i + 32)), _mm256_loadu_si256((const __m256i*)(row + i + 32))));
        _mm256_store_si256((__m256i*)(dst + i + 48), _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(dst + i + 48)), _mm256_loadu_si256((const __m256i*)(row + i + 48))));
    }
    for (; i < h; i += 16)
        _mm256_store_si256((__m256i*)(dst + i), _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(dst + i)), _mm256_loadu_si256((const __m256i*)(row + i))));
}

BITCHESS_AVX2_ATTR
inline void accAdd4AVX2(int16_t* __restrict dst, const int16_t* __restrict r0, const int16_t* __restrict r1,
                        const int16_t* __restrict r2, const int16_t* __restrict r3, int h) {
    int i = 0;
    for (; i + 32 <= h; i += 32) {
        __m256i v0 = _mm256_load_si256((const __m256i*)(dst + i));
        __m256i v1 = _mm256_load_si256((const __m256i*)(dst + i + 16));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(r0 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(r0 + i + 16)));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(r1 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(r1 + i + 16)));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(r2 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(r2 + i + 16)));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256((const __m256i*)(r3 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256((const __m256i*)(r3 + i + 16)));
        _mm256_store_si256((__m256i*)(dst + i), v0);
        _mm256_store_si256((__m256i*)(dst + i + 16), v1);
    }
    for (; i < h; i += 16) {
        __m256i v = _mm256_load_si256((const __m256i*)(dst + i));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(r0 + i)));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(r1 + i)));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(r2 + i)));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(r3 + i)));
        _mm256_store_si256((__m256i*)(dst + i), v);
    }
}

BITCHESS_AVX2_ATTR
inline void accSub4AVX2(int16_t* __restrict dst, const int16_t* __restrict r0, const int16_t* __restrict r1,
                        const int16_t* __restrict r2, const int16_t* __restrict r3, int h) {
    int i = 0;
    for (; i + 32 <= h; i += 32) {
        __m256i v0 = _mm256_load_si256((const __m256i*)(dst + i));
        __m256i v1 = _mm256_load_si256((const __m256i*)(dst + i + 16));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(r0 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(r0 + i + 16)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(r1 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(r1 + i + 16)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(r2 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(r2 + i + 16)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256((const __m256i*)(r3 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256((const __m256i*)(r3 + i + 16)));
        _mm256_store_si256((__m256i*)(dst + i), v0);
        _mm256_store_si256((__m256i*)(dst + i + 16), v1);
    }
    for (; i < h; i += 16) {
        __m256i v = _mm256_load_si256((const __m256i*)(dst + i));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(r0 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(r1 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(r2 + i)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(r3 + i)));
        _mm256_store_si256((__m256i*)(dst + i), v);
    }
}

BITCHESS_AVX2_ATTR
inline void accSubCopyAVX2(const int16_t* __restrict src, int16_t* __restrict dst, const int16_t* __restrict s0, int h) {
    for (int i = 0; i < h; i += 16)
        _mm256_store_si256((__m256i*)(dst + i), _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(src + i)), _mm256_loadu_si256((const __m256i*)(s0 + i))));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
inline int hkp64OutAVX2(const int16_t* __restrict us, const int16_t* __restrict them) {
    const HKP64NNUE& n = g_hkp64;
    alignas(64) int16_t x[512];
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vqa = _mm256_set1_epi16((int16_t)n.qa);
    for (int i = 0; i < 256; i += 16) {
        __m256i vu = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(us + i)), zero), vqa);
        __m256i vt = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(them + i)), zero), vqa);
        _mm256_store_si256((__m256i*)(x + i), vu);
        _mm256_store_si256((__m256i*)(x + 256 + i), vt);
    }
    alignas(64) int16_t h1[32];
    const __m128i half1024 = _mm_set1_epi32(512);
    const __m128i z128 = _mm_setzero_si128();
    const __m128i qa128 = _mm_set1_epi32(n.qa);
    for (int r = 0; r < 32; r += 4) {
        const int16_t* w0 = n.l1W.data() + (size_t)(r + 0) * 512;
        const int16_t* w1 = n.l1W.data() + (size_t)(r + 1) * 512;
        const int16_t* w2 = n.l1W.data() + (size_t)(r + 2) * 512;
        const int16_t* w3 = n.l1W.data() + (size_t)(r + 3) * 512;
        __m256i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        for (int i = 0; i < 512; i += 16) {
            __m256i vx = _mm256_load_si256((const __m256i*)(x + i));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(vx, _mm256_loadu_si256((const __m256i*)(w0 + i))));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(vx, _mm256_loadu_si256((const __m256i*)(w1 + i))));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(vx, _mm256_loadu_si256((const __m256i*)(w2 + i))));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(vx, _mm256_loadu_si256((const __m256i*)(w3 + i))));
        }
        __m256i t01 = _mm256_hadd_epi32(s0, s1);
        __m256i t23 = _mm256_hadd_epi32(s2, s3);
        __m256i t0123 = _mm256_hadd_epi32(t01, t23);
        __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(t0123), _mm256_extracti128_si256(t0123, 1));
        sums = _mm_add_epi32(sums, _mm_loadu_si128((const __m128i*)(n.l1B.data() + r)));
        sums = _mm_srai_epi32(_mm_add_epi32(sums, half1024), 10);
        sums = _mm_min_epi32(_mm_max_epi32(sums, z128), qa128);
        alignas(16) int32_t tmp[4];
        _mm_store_si128((__m128i*)tmp, sums);
        h1[r + 0] = (int16_t)tmp[0];
        h1[r + 1] = (int16_t)tmp[1];
        h1[r + 2] = (int16_t)tmp[2];
        h1[r + 3] = (int16_t)tmp[3];
    }
    const __m256i vh1_0 = _mm256_load_si256((const __m256i*)(h1 + 0));
    const __m256i vh1_1 = _mm256_load_si256((const __m256i*)(h1 + 16));
    int64_t outSum = n.outB;
    for (int r = 0; r < 32; r += 4) {
        const int16_t* u0 = n.l2W.data() + (size_t)(r + 0) * 32;
        const int16_t* u1 = n.l2W.data() + (size_t)(r + 1) * 32;
        const int16_t* u2 = n.l2W.data() + (size_t)(r + 2) * 32;
        const int16_t* u3 = n.l2W.data() + (size_t)(r + 3) * 32;
        __m256i s0 = _mm256_add_epi32(_mm256_madd_epi16(vh1_0, _mm256_loadu_si256((const __m256i*)(u0 + 0))),
                                      _mm256_madd_epi16(vh1_1, _mm256_loadu_si256((const __m256i*)(u0 + 16))));
        __m256i s1 = _mm256_add_epi32(_mm256_madd_epi16(vh1_0, _mm256_loadu_si256((const __m256i*)(u1 + 0))),
                                      _mm256_madd_epi16(vh1_1, _mm256_loadu_si256((const __m256i*)(u1 + 16))));
        __m256i s2 = _mm256_add_epi32(_mm256_madd_epi16(vh1_0, _mm256_loadu_si256((const __m256i*)(u2 + 0))),
                                      _mm256_madd_epi16(vh1_1, _mm256_loadu_si256((const __m256i*)(u2 + 16))));
        __m256i s3 = _mm256_add_epi32(_mm256_madd_epi16(vh1_0, _mm256_loadu_si256((const __m256i*)(u3 + 0))),
                                      _mm256_madd_epi16(vh1_1, _mm256_loadu_si256((const __m256i*)(u3 + 16))));
        __m256i t01 = _mm256_hadd_epi32(s0, s1);
        __m256i t23 = _mm256_hadd_epi32(s2, s3);
        __m256i t0123 = _mm256_hadd_epi32(t01, t23);
        __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(t0123), _mm256_extracti128_si256(t0123, 1));
        sums = _mm_add_epi32(sums, _mm_loadu_si128((const __m128i*)(n.l2B.data() + r)));
        sums = _mm_srai_epi32(_mm_add_epi32(sums, half1024), 10);
        sums = _mm_min_epi32(_mm_max_epi32(sums, z128), qa128);
        alignas(16) int32_t tmp[4];
        _mm_store_si128((__m128i*)tmp, sums);
        outSum += (int64_t)n.outW[r + 0] * tmp[0] + (int64_t)n.outW[r + 1] * tmp[1] +
                  (int64_t)n.outW[r + 2] * tmp[2] + (int64_t)n.outW[r + 3] * tmp[3];
    }
    return (int)(outSum * n.scale / ((int64_t)n.qa * n.qo));
}
#endif

inline int bucketedOut(const int16_t* __restrict us, const int16_t* __restrict them,
                       const Board& b, const BucketedNNUE& n) {
    const int h = n.h;
    const int pieceCount = popcount(b.all);
    const int outputBucket = std::min(NN_OUTPUT_BUCKETS - 1, std::max(0, (pieceCount - 2) / 4));
    const int16_t* weights = n.outW.data() + (size_t)outputBucket * 2 * h;
    int64_t sum = 0;
#if defined(__x86_64__) || defined(_M_X64)
    const uint8_t mode = n.simdOutMode[outputBucket];
    if (mode == 1) {
        sum = BITCHESS_HAS_AVX2 ? bucketedDotAVX2(us, them, weights, weights + h, h)
                                : bucketedDotSSE2(us, them, weights, weights + h, h);
    } else if (mode == 3 && BITCHESS_HAS_AVX2) {
        sum = bucketedDotAVX2Shift(us, them, weights, weights + h, h) + n.outWideBias[outputBucket];
    } else if (mode == 2 && BITCHESS_HAS_AVX2) {
        sum = bucketedDotAVX2Wide(us, them, weights, weights + h, h);
    } else
#endif
    {
        for (int i = 0; i < h; i++) {
            const int32_t aUs = std::min(std::max((int32_t)us[i], 0), n.qa);
            const int32_t aThem = std::min(std::max((int32_t)them[i], 0), n.qa);
            sum += (int64_t)aUs * aUs * weights[i];
            sum += (int64_t)aThem * aThem * weights[h + i];
        }
    }
    const int effScale = (g_evalScale > 0) ? g_evalScale : n.scale;
    const int64_t numerator = (sum + (int64_t)n.outBias[outputBucket] * n.qa) * effScale;
    const int64_t denominator = (int64_t)n.qa * n.qa * n.qb;
    return (int)(numerator / denominator);
}

inline void addThreatFeatures32(const Board& b, int persp, bool mirrorFiles, const BucketedNNUE& n, int32_t* __restrict av) {
    if (n.threatInputs <= 0) return;
    const int h = n.h;
    U64 occ = b.all;
    while (occ) {
        const int toSq = popLsb(occ);
        const int vColor = (b.occ[BLACK] & bit(toSq)) ? BLACK : WHITE;
        const int relVictim = (vColor == persp ? 0 : 6) + b.mb[toSq];
        int orientedTo = toSq;
        if (persp == BLACK) orientedTo ^= 56;
        if (mirrorFiles) orientedTo ^= 7;
        U64 att = b.attackersTo(toSq, b.all);
        while (att) {
            const int fromSq = popLsb(att);
            const int aColor = (b.occ[BLACK] & bit(fromSq)) ? BLACK : WHITE;
            const int relAtk = (aColor == persp ? 0 : 6) + b.mb[fromSq];
            const size_t tIdx = (size_t)(relAtk * 12 + relVictim) * 64 + orientedTo;
            const int16_t* __restrict row = n.wThreat.data() + tIdx * h;
            for (int i = 0; i < h; i++) av[i] += row[i];
        }
    }
}

int bucketedNNUEEval(const Board& b, const BucketedNNUE& n) {
    const int h = n.h;
    alignas(64) int32_t acc[2 * NN_MAXH];
    for (int persp = 0; persp < 2; persp++)
        std::copy(n.b1.begin(), n.b1.end(), acc + (size_t)persp * h);

    for (int persp = 0; persp < 2; persp++) {
        int bucket; bool mirrorFiles;
        kingBucketInfo(b, persp, bucket, mirrorFiles, n.kingBuckets);
        int32_t* __restrict av = acc + (size_t)persp * h;
        for (int color = 0; color < 2; color++)
            for (int piece = 0; piece < 6; piece++) {
                U64 pieces = b.pc[color][piece];
                while (pieces) {
                    int square = popLsb(pieces);
                    if (persp == BLACK) square ^= 56;
                    if (mirrorFiles) square ^= 7;
                    const int relativePiece = (color == persp ? 0 : 6) + piece;
                    const size_t feature = (size_t)bucket * 768 + relativePiece * 64 + square;
                    const int16_t* __restrict row = n.w1.data() + feature * h;
                    for (int i = 0; i < h; i++) av[i] += row[i];
                }
            }
        if (n.threatInputs > 0) addThreatFeatures32(b, persp, mirrorFiles, n, av);
    }

    const int pieceCount = popcount(b.all);
    const int outputBucket = std::min(NN_OUTPUT_BUCKETS - 1, std::max(0, (pieceCount - 2) / 4));
    const int us = b.stm, them = us ^ 1;
    const int16_t* weights = n.outW.data() + (size_t)outputBucket * 2 * h;
    int64_t sum = 0;
    for (int i = 0; i < h; i++) {
        const int32_t aUs = std::min(std::max(acc[(size_t)us * h + i], 0), n.qa);
        const int32_t aThem = std::min(std::max(acc[(size_t)them * h + i], 0), n.qa);
        sum += (int64_t)aUs * aUs * weights[i];
        sum += (int64_t)aThem * aThem * weights[h + i];
    }
    const int effScale = (g_evalScale > 0) ? g_evalScale : n.scale;
    const int64_t numerator = (sum + (int64_t)n.outBias[outputBucket] * n.qa) * effScale;
    const int64_t denominator = (int64_t)n.qa * n.qa * n.qb;
    return (int)(numerator / denominator);
}

inline int averageNNUE(int first, int second) {
    return (int)(((int64_t)first + second) / 2);
}

int nnue768Eval(const Board& b) {
    const NNUE768& n = g_nnue768;
    alignas(64) int32_t ft[2][512];
    for (int persp = 0; persp < 2; persp++) {
        std::copy(n.ftB.begin(), n.ftB.end(), ft[persp]);
        for (int color = 0; color < 2; color++)
            for (int piece = 0; piece < 6; piece++) {
                U64 pieces = b.pc[color][piece];
                while (pieces) {
                    int square = popLsb(pieces);
                    if (persp == BLACK) square ^= 56;
                    const int relativePiece = (color == persp ? 0 : 6) + piece;
                    const size_t feature = (size_t)relativePiece * 64 + square;
                    const int16_t* row = n.ftW.data() + feature * n.h;
                    for (int i = 0; i < n.h; i++) ft[persp][i] += row[i];
                }
            }
        for (int i = 0; i < n.h; i++)
            ft[persp][i] = std::min(n.qa, std::max(0, ft[persp][i]));
    }

    alignas(64) int32_t input[1024];
    std::copy(ft[b.stm], ft[b.stm] + n.h, input);
    std::copy(ft[b.stm ^ 1], ft[b.stm ^ 1] + n.h, input + n.h);

    int32_t hidden1[32];
    for (int row = 0; row < n.l1; row++) {
        int64_t sum = n.l1B[row];
        const int8_t* weights = n.l1W.data() + (size_t)row * 1024;
        for (int i = 0; i < 1024; i++) sum += (int64_t)weights[i] * input[i];
        const int64_t activation = sum / n.qb;
        hidden1[row] = (int32_t)std::min<int64_t>(n.qa, std::max<int64_t>(0, activation));
    }

    int32_t hidden2[32];
    for (int row = 0; row < n.l2; row++) {
        int64_t sum = n.l2B[row];
        const int8_t* weights = n.l2W.data() + (size_t)row * n.l1;
        for (int i = 0; i < n.l1; i++) sum += (int64_t)weights[i] * hidden1[i];
        const int64_t activation = sum / n.qb;
        hidden2[row] = (int32_t)std::min<int64_t>(n.qa, std::max<int64_t>(0, activation));
    }

    int64_t output = n.outB;
    for (int i = 0; i < n.l2; i++) output += (int64_t)n.outW[i] * hidden2[i];
    return (int)(output * n.scale / ((int64_t)n.qa * n.qb));
}

// ---------- NNUE accumulators ----------
// The accumulators are NOT stored in Board (that made every copy-make bigger). They live on a per-ply stack in
// Search and are computed lazily: only when a node really needs an evaluation, and then incrementally from the
// parent's accumulator (parent board + move), falling back to a full refresh.
struct alignas(64) Acc {
    int16_t v[2][NN_MAXH];
    int16_t pad[32];  // stagger by 64B to avoid 4KB L1D cache-set aliasing between adjacent plies
};
inline int nnIdx(int c, int p, int sq, int persp) {
    return ((c == persp ? 0 : 1) * 6 + p) * 64 + (persp == WHITE ? sq : (sq ^ 56));
}
void accRefresh(Acc& a, const Board& b) {  // rebuild both accumulators from the pieces on the board
    const int h = g_nnue.h;
    for (int persp = 0; persp < 2; persp++) {
        int16_t* __restrict av = a.v[persp];
        for (int i = 0; i < h; i++) av[i] = g_nnue.b1[i];
        for (int c = 0; c < 2; c++)
            for (int p = 0; p < 6; p++) {
                U64 bb = b.pc[c][p];
                while (bb) {
                    const int16_t* __restrict row = &g_nnue.w1[(size_t)nnIdx(c, p, popLsb(bb), persp) * h];
                    for (int i = 0; i < h; i++) av[i] = (int16_t)(av[i] + row[i]);
                }
            }
    }
}
// dst = src + add[0] (+ add[1]) - sub[0] (- sub[1]): one pass, no intermediate copy, auto-vectorises cleanly.
template <int NA, int NS>
inline void accFused(const int16_t* __restrict src, int16_t* __restrict dst,
                     const int16_t* const* ar, const int16_t* const* sr, int h) {
    const int16_t* __restrict a0 = ar[0];
    const int16_t* __restrict a1 = NA > 1 ? ar[1] : ar[0];
    const int16_t* __restrict s0 = sr[0];
    const int16_t* __restrict s1 = NS > 1 ? sr[1] : sr[0];
    for (int i = 0; i < h; i++) {
        int32_t x = (int32_t)src[i] + a0[i] - s0[i];
        if (NA > 1) x += a1[i];
        if (NS > 1) x -= s1[i];
        dst[i] = (int16_t)x;
    }
}
// Null move: the accumulators are identical to the parent's.
inline void accCopy(const Acc& src, Acc& dst) {
    const int h = g_nnue.h;
    for (int persp = 0; persp < 2; persp++) {
        const int16_t* __restrict s = src.v[persp];
        int16_t* __restrict d = dst.v[persp];
        for (int i = 0; i < h; i++) d[i] = s[i];
    }
}
// `src` holds the parent's accumulators; `dst` receives the position after `m` (mirrors Board::make).
void accCopyAndApply(const Acc& src, Acc& dst, const Board& par, const Move& m) {
    const int h = g_nnue.h, us = par.stm, them = us ^ 1, p = par.mb[m.from];
    int addP[2], addS[2], addSide[2], subP[2], subS[2], subSide[2], na = 0, ns = 0;
    auto add = [&](int c, int pt, int sq) { addSide[na] = c; addP[na] = pt; addS[na] = sq; na++; };
    auto sub = [&](int c, int pt, int sq) { subSide[ns] = c; subP[ns] = pt; subS[ns] = sq; ns++; };
    if (m.flags & F_EP) sub(them, PAWN, us == WHITE ? m.to - 8 : m.to + 8);
    else if (m.flags & F_CAPTURE) sub(them, par.mb[m.to], m.to);
    if (m.flags & F_CASTLE) {
        const int base = us == WHITE ? 0 : 56;
        const bool kside = m.to > m.from;
        const int kTo = base + (kside ? 6 : 2);
        const int rTo = base + (kside ? 5 : 3);
        sub(us, KING, m.from); sub(us, ROOK, m.to);
        add(us, KING, kTo);    add(us, ROOK, rTo);
    } else {
        sub(us, p, m.from);
        add(us, m.promo ? m.promo : p, m.to);
    }
    for (int persp = 0; persp < 2; persp++) {
        const int16_t *ar[2] = {nullptr, nullptr}, *sr[2] = {nullptr, nullptr};
        for (int k = 0; k < na; k++) ar[k] = &g_nnue.w1[(size_t)nnIdx(addSide[k], addP[k], addS[k], persp) * h];
        for (int k = 0; k < ns; k++) sr[k] = &g_nnue.w1[(size_t)nnIdx(subSide[k], subP[k], subS[k], persp) * h];
        const int16_t* s = src.v[persp];
        int16_t* d = dst.v[persp];
        if (na == 1 && ns == 1) accFused<1, 1>(s, d, ar, sr, h);
        else if (na == 1 && ns == 2) accFused<1, 2>(s, d, ar, sr, h);
        else accFused<2, 2>(s, d, ar, sr, h);  // castling (king + rook move)
    }
}

void bucketedCopyAndApplyPersp(const BucketedNNUE& n, const int16_t* __restrict s, int16_t* __restrict d,
                               const Board& par, const Move& m, int bucket, bool mirror, int persp) {
    const int h = n.h, us = par.stm, them = us ^ 1, p = par.mb[m.from];
    int addP[2], addS[2], addSide[2], subP[2], subS[2], subSide[2], na = 0, ns = 0;
    auto add = [&](int c, int pt, int sq) { addSide[na] = c; addP[na] = pt; addS[na] = sq; na++; };
    auto sub = [&](int c, int pt, int sq) { subSide[ns] = c; subP[ns] = pt; subS[ns] = sq; ns++; };
    if (m.flags & F_EP) sub(them, PAWN, us == WHITE ? m.to - 8 : m.to + 8);
    else if (m.flags & F_CAPTURE) sub(them, par.mb[m.to], m.to);
    if (m.flags & F_CASTLE) {
        const int base = us == WHITE ? 0 : 56;
        const bool kside = m.to > m.from;
        const int kTo = base + (kside ? 6 : 2);
        const int rTo = base + (kside ? 5 : 3);
        sub(us, KING, m.from); sub(us, ROOK, m.to);
        add(us, KING, kTo);    add(us, ROOK, rTo);
    } else {
        sub(us, p, m.from);
        add(us, m.promo ? m.promo : p, m.to);
    }
    const int16_t* w1 = n.w1.data();
    const int16_t *ar[2] = {nullptr, nullptr}, *sr[2] = {nullptr, nullptr};
    for (int k = 0; k < na; k++) ar[k] = w1 + bucketedIdx(bucket, mirror, addSide[k], addP[k], addS[k], persp) * h;
    for (int k = 0; k < ns; k++) sr[k] = w1 + bucketedIdx(bucket, mirror, subSide[k], subP[k], subS[k], persp) * h;
#if defined(__x86_64__) || defined(_M_X64)
    if (BITCHESS_HAS_AVX2 && (h % 16 == 0)) {
        if (na == 1 && ns == 1) accFusedAVX2_11(s, d, ar[0], sr[0], h);
        else if (na == 1 && ns == 2) accFusedAVX2_12(s, d, ar[0], sr[0], sr[1], h);
        else accFusedAVX2_22(s, d, ar[0], ar[1], sr[0], sr[1], h);
        return;
    }
#endif
    if (na == 1 && ns == 1) accFused<1, 1>(s, d, ar, sr, h);
    else if (na == 1 && ns == 2) accFused<1, 2>(s, d, ar, sr, h);
    else accFused<2, 2>(s, d, ar, sr, h);
}

inline int hkpKingSq(const Board& b, int persp) {
    const int ksq = lsb(b.pc[persp][KING]);
    return persp == WHITE ? ksq : (ksq ^ 56);
}
inline size_t hkp64Idx(int ksqO, int color, int piece, int sq, int persp) {
    const int sqO = persp == WHITE ? sq : (sq ^ 56);
    const int rel = (color != persp) ? 1 : 0;
    return (size_t)ksqO * 640 + (size_t)(rel * 5 + piece) * 64 + (size_t)sqO;
}
inline int hkp64Out(const int16_t* __restrict us, const int16_t* __restrict them) {
#if defined(__x86_64__) || defined(_M_X64)
    if (g_hasAVX2) return hkp64OutAVX2(us, them);
#endif
    const HKP64NNUE& n = g_hkp64;
    int32_t x[512];
    for (int i = 0; i < 256; i++) {
        x[i] = std::min(n.qa, std::max(0, (int32_t)us[i]));
        x[256 + i] = std::min(n.qa, std::max(0, (int32_t)them[i]));
    }
    int32_t h1[32];
    for (int r = 0; r < 32; r++) {
        const int16_t* w = n.l1W.data() + (size_t)r * 512;
        int32_t s = n.l1B[r];
        for (int i = 0; i < 512; i++) s += x[i] * (int32_t)w[i];
        s = (s + 512) >> 10;
        h1[r] = std::min(n.qa, std::max(0, s));
    }
    int64_t outSum = n.outB;
    for (int r = 0; r < 32; r++) {
        const int16_t* w = n.l2W.data() + (size_t)r * 32;
        int32_t s = n.l2B[r];
        for (int i = 0; i < 32; i++) s += h1[i] * (int32_t)w[i];
        s = (s + 512) >> 10;
        const int32_t h2 = std::min(n.qa, std::max(0, s));
        outSum += (int64_t)n.outW[r] * h2;
    }
    return (int)(outSum * n.scale / ((int64_t)n.qa * n.qo));
}
int hkp64EvalFull(const Board& b) {
    const HKP64NNUE& n = g_hkp64;
    alignas(64) int16_t acc[2][256];
    for (int persp = 0; persp < 2; persp++) {
        std::copy(n.ftB.begin(), n.ftB.end(), acc[persp]);
        const int ksqO = hkpKingSq(b, persp);
        for (int c = 0; c < 2; c++) {
            for (int p = 0; p < 5; p++) {
                U64 bb = b.pc[c][p];
                while (bb) {
                    const int sq = popLsb(bb);
                    const int16_t* row = n.ftW.data() + hkp64Idx(ksqO, c, p, sq, persp) * 256;
                    for (int i = 0; i < 256; i++) acc[persp][i] = (int16_t)(acc[persp][i] + row[i]);
                }
            }
        }
    }
    return hkp64Out(acc[b.stm], acc[b.stm ^ 1]);
}
void hkpCopyAndApplyPersp(const int16_t* __restrict s, int16_t* __restrict d,
                          const Board& par, const Move& m, int ksqO, int persp) {
    const int h = 256, us = par.stm, them = us ^ 1, p = par.mb[m.from];
    int addP[2], addS[2], addSide[2], subP[2], subS[2], subSide[2], na = 0, ns = 0;
    auto add = [&](int c, int pt, int sq) { if (pt != KING) { addSide[na] = c; addP[na] = pt; addS[na] = sq; na++; } };
    auto sub = [&](int c, int pt, int sq) { if (pt != KING) { subSide[ns] = c; subP[ns] = pt; subS[ns] = sq; ns++; } };
    if (m.flags & F_EP) sub(them, PAWN, us == WHITE ? m.to - 8 : m.to + 8);
    else if (m.flags & F_CAPTURE) sub(them, par.mb[m.to], m.to);
    if (m.flags & F_CASTLE) {
        const int base = us == WHITE ? 0 : 56;
        const bool kside = m.to > m.from;
        const int kTo = base + (kside ? 6 : 2);
        const int rTo = base + (kside ? 5 : 3);
        sub(us, KING, m.from); sub(us, ROOK, m.to);
        add(us, KING, kTo);    add(us, ROOK, rTo);
    } else {
        sub(us, p, m.from);
        add(us, m.promo ? m.promo : p, m.to);
    }
    if (na == 0 && ns == 0) {
        std::memcpy(d, s, (size_t)h * sizeof(int16_t));
        return;
    }
    const int16_t* ftW = g_hkp64.ftW.data();
    const int16_t *ar[2] = {nullptr, nullptr}, *sr[2] = {nullptr, nullptr};
    for (int k = 0; k < na; k++) ar[k] = ftW + hkp64Idx(ksqO, addSide[k], addP[k], addS[k], persp) * h;
    for (int k = 0; k < ns; k++) sr[k] = ftW + hkp64Idx(ksqO, subSide[k], subP[k], subS[k], persp) * h;
    if (na == 0 && ns == 1) {
#if defined(__x86_64__) || defined(_M_X64)
        if (g_hasAVX2) { accSubCopyAVX2(s, d, sr[0], h); return; }
#endif
        for (int i = 0; i < h; i++) d[i] = (int16_t)(s[i] - sr[0][i]);
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (g_hasAVX2) {
        if (na == 1 && ns == 1) accFusedAVX2_11(s, d, ar[0], sr[0], h);
        else if (na == 1 && ns == 2) accFusedAVX2_12(s, d, ar[0], sr[0], sr[1], h);
        else accFusedAVX2_22(s, d, ar[0], ar[1], sr[0], sr[1], h);
        return;
    }
#endif
    if (na == 1 && ns == 1) accFused<1, 1>(s, d, ar, sr, h);
    else if (na == 1 && ns == 2) accFused<1, 2>(s, d, ar, sr, h);
    else accFused<2, 2>(s, d, ar, sr, h);
}

// From-scratch evaluation (used by the CLI "eval" mode and as the reference in NNUE_CHECK builds).
int nnueEvalFull(const Board& b) {
    if (g_useHKP64) return hkp64EvalFull(b);
    if (g_useNNUE768) return nnue768Eval(b);
    if (g_useBucketedNNUE) {
        const int primary = bucketedNNUEEval(b, g_bucketedNNUE);
        return g_useBucketedNNUE2
            ? averageNNUE(primary, bucketedNNUEEval(b, g_bucketedNNUE2))
            : primary;
    }
    Acc t;
    accRefresh(t, b);
    return nnueOut(t.v[b.stm], t.v[b.stm ^ 1]);
}
int evaluate(const Board& b) {
    if (insufficientMaterial(b)) return 0;
    if (g_useNNUE) return nnueEvalFull(b);
    const int connected = (g_feat & 8192) ? connectedPawnScore(b) : 0;
    const int defense = tacticalDefenseScore(b);
    return evaluateHCE(b) + (b.stm == WHITE ? connected + defense : -connected - defense);
}

// ---------- Search ----------
constexpr int INF = 32000, MATE = 31000, MAX_PLY = 100;
std::atomic<bool> g_stop{false};       // set by the UCI thread to interrupt a running search
std::atomic<bool> g_pondering{false};  // true while searching in UCI "go ponder" mode before "ponderhit"/"stop"
std::atomic<int64_t> g_ponderHitNs{0}; // steady_clock timestamp (ns) when "ponderhit" started our real clock
bool g_uciPonderOpt = false;
bool g_showWdl = true;

// Format UCI score token ("cp X" / "mate M") and optional "wdl W D L" (permille) when UCI_ShowWDL is enabled.
inline std::string formatScoreAndWdl(int sc, int pieceCount) {
    std::string out;
    if (std::abs(sc) >= MATE - MAX_PLY) {
        const int mateMoves = sc > 0 ? (MATE - sc + 1) / 2 : -(MATE + sc) / 2;
        out = "score mate " + std::to_string(mateMoves);
        if (g_showWdl)
            out += (sc > 0) ? " wdl 1000 0 0" : " wdl 0 0 1000";
        return out;
    }
    // Normalize internal centipawns relative to g_evalScale (~1.00 = +100 cp; matches 0.58x at legacy SCALE=400).
    const int rawCp = std::max(-20000, std::min(20000, sc));
    const int dispScale = (g_evalScale > 0) ? g_evalScale : 400;
    const int cp = (rawCp * 232) / dispScale;
    out = "score cp " + std::to_string(cp);
    if (g_showWdl) {
        const int m = std::max(8, std::min(32, pieceCount));
        const double x = static_cast<double>(m) / 32.0;
        const double a = 150.0 + 70.0 * x;
        const double b = 75.0 + 35.0 * x;
        int w = static_cast<int>(std::llround(1000.0 / (1.0 + std::exp((a - cp) / b))));
        int l = static_cast<int>(std::llround(1000.0 / (1.0 + std::exp((a + cp) / b))));
        w = std::max(0, std::min(1000, w));
        l = std::max(0, std::min(1000 - w, l));
        const int d = 1000 - w - l;
        out += " wdl " + std::to_string(w) + " " + std::to_string(d) + " " + std::to_string(l);
    }
    return out;
}

static inline int64_t nowSteadyNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------- Transposition table ----------
// Lock-free so that all search threads can share it: a slot is two 64-bit words {key ^ data, data}. A torn
// write from another thread fails the XOR check, so a probe returns either a consistent entry or a miss.
// The index is a multiply-shift, so any Hash size in MB is used in full (not just the next power of two).
enum { TT_EXACT, TT_LOWER, TT_UPPER };
constexpr int16_t TT_NO_EVAL = -32001;
struct TTEntry {  // decoded view of a slot
    Move move;
    int16_t rawEval = TT_NO_EVAL;
    int16_t score = 0;
    int8_t depth = 0;
    uint8_t gf = 0;  // bit 7: ttPv | bits 2..6: generation (1..31) | bits 0..1: flag
};
inline uint16_t packMove16(const Move& m) {
    uint16_t kind = 0;
    if (m.promo) kind = (uint16_t)(((m.flags & F_CAPTURE) ? 8 : 4) + m.promo);
    else if (m.flags & F_CAPTURE) kind = 1;
    else if (m.flags & F_DOUBLE)  kind = 2;
    else if (m.flags & F_EP)      kind = 3;
    else if (m.flags & F_CASTLE)  kind = 4;
    return (uint16_t)((m.from & 63) | ((m.to & 63) << 6) | (kind << 12));
}
inline Move unpackMove16(uint16_t p) {
    Move m;
    m.from = (uint8_t)(p & 63);
    m.to = (uint8_t)((p >> 6) & 63);
    const uint16_t kind = (p >> 12) & 15;
    if (kind == 1) m.flags = F_CAPTURE;
    else if (kind == 2) m.flags = F_DOUBLE;
    else if (kind == 3) m.flags = F_EP;
    else if (kind == 4) m.flags = F_CASTLE;
    else if (kind >= 5 && kind <= 8) { m.promo = (uint8_t)(kind - 4); m.flags = 0; }
    else if (kind >= 9 && kind <= 12) { m.promo = (uint8_t)(kind - 8); m.flags = F_CAPTURE; }
    return m;
}
inline int toTT(int score, int ply) {  // mate scores are stored relative to the node
    if (score >= MATE - MAX_PLY) return score + ply;
    if (score <= -(MATE - MAX_PLY)) return score - ply;
    return score;
}
inline int fromTT(int score, int ply) {
    if (score >= MATE - MAX_PLY) return score - ply;
    if (score <= -(MATE - MAX_PLY)) return score + ply;
    return score;
}
struct TT {
    struct Slot { std::atomic<U64> x{0}, d{0}; };
    struct alignas(64) Cluster { Slot s[4]; };
    static_assert(sizeof(Cluster) == 64, "TT Cluster must fit one 64-byte cache line");
    Cluster* t = nullptr;
    size_t n = 0;
    std::atomic<uint8_t> gen{1};  // 1..31 so a valid packed entry always has gf >= 4 (d != 0)
    TT() = default;
    TT(const TT&) = delete;
    TT& operator=(const TT&) = delete;
    ~TT() {
        if (t) ::operator delete(t, std::align_val_t(64));
    }
    static U64 pack(const TTEntry& e) {
        return (U64)packMove16(e.move) | ((U64)(uint16_t)e.rawEval << 16) |
               ((U64)(uint16_t)e.score << 32) | ((U64)(uint8_t)e.depth << 48) | ((U64)e.gf << 56);
    }
    static TTEntry unpack(U64 d) {
        TTEntry e;
        e.move = unpackMove16((uint16_t)d);
        e.rawEval = (int16_t)(uint16_t)(d >> 16);
        e.score = (int16_t)(uint16_t)(d >> 32); e.depth = (int8_t)(uint8_t)(d >> 48); e.gf = (uint8_t)(d >> 56);
        return e;
    }
    size_t idx(U64 key) const { return (size_t)(((unsigned __int128)key * n) >> 64); }
    void resize(size_t mb) {
        if (t) { ::operator delete(t, std::align_val_t(64)); t = nullptr; }
        n = std::max<size_t>(256, mb * 1024 * 1024 / sizeof(Cluster));
        t = static_cast<Cluster*>(::operator new(n * sizeof(Cluster), std::align_val_t(64)));
        for (size_t i = 0; i < n; i++) new (&t[i]) Cluster();
        gen.store(1, std::memory_order_relaxed);
    }
    void clear() {
        for (size_t i = 0; i < n; i++)
            for (int k = 0; k < 4; k++) {
                t[i].s[k].x.store(0, std::memory_order_relaxed);
                t[i].s[k].d.store(0, std::memory_order_relaxed);
            }
        gen.store(1, std::memory_order_relaxed);
    }
    void newSearch() {
        uint8_t g = gen.load(std::memory_order_relaxed);
        gen.store((uint8_t)((g % 31) + 1), std::memory_order_relaxed);
    }
    void prefetch(U64 key) const { __builtin_prefetch(&t[idx(key)]); }
    bool probe(U64 key, TTEntry& out) const {
        const Cluster& cl = t[idx(key)];
        for (int k = 0; k < 4; k++) {
            U64 d = cl.s[k].d.load(std::memory_order_relaxed), x = cl.s[k].x.load(std::memory_order_relaxed);
            if (d != 0 && (x ^ d) == key) {
                out = unpack(d);
                return true;
            }
        }
        return false;
    }
    void store(U64 key, const Move& m, int score, int depth, int flag, bool isPv = false, int16_t rawEval = TT_NO_EVAL) {
        Cluster& cl = t[idx(key)];
        const uint8_t g = gen.load(std::memory_order_relaxed);
        int victim = 0, worstVal = INT32_MAX;
        U64 victimOd = 0;
        bool same = false;
        for (int k = 0; k < 4; k++) {
            U64 od = cl.s[k].d.load(std::memory_order_relaxed), ox = cl.s[k].x.load(std::memory_order_relaxed);
            if (od == 0) { victim = k; victimOd = 0; same = false; break; }
            if ((ox ^ od) == key) { victim = k; victimOd = od; same = true; break; }
            const TTEntry old = unpack(od);
            const int age = (31 + (int)g - (int)((old.gf >> 2) & 31)) % 31;
            const int val = (int)old.depth - 4 * age + ((old.gf & 3) == TT_EXACT ? 2 : 0);
            if (val < worstVal) { worstVal = val; victim = k; victimOd = od; }
        }
        const TTEntry old = unpack(victimOd);
        if (same && flag != TT_EXACT && ((old.gf >> 2) & 31) == g && depth + 2 < old.depth) return;
        TTEntry e;
        e.move = (m.from != m.to || !same) ? m : old.move;
        e.rawEval = (rawEval != TT_NO_EVAL || !same) ? rawEval : old.rawEval;
        e.score = (int16_t)score; e.depth = (int8_t)std::min(depth, 100);
        const bool keepPv = isPv || (same && (old.gf & 0x80) != 0);
        e.gf = (uint8_t)((keepPv ? 0x80 : 0) | (g << 2) | flag);
        const U64 nd = pack(e);
        cl.s[victim].d.store(nd, std::memory_order_relaxed);
        cl.s[victim].x.store(key ^ nd, std::memory_order_relaxed);
    }
};

inline bool sameMove(const Move& a, const Move& b) {
    return a.from == b.from && a.to == b.to && a.promo == b.promo;
}
inline bool isQuiet(const Move& m) { return !(m.flags & (F_CAPTURE | F_EP)) && !m.promo; }

// Search feature bits (UCI option "Features", env FEATURES for the CLI modes). 0 = exactly the v6 search.
//   1 = "improving" flag (RFP / LMP / LMR)   2 = history-based LMR   4 = countermove ordering
//   8 = transposition table in qsearch      16 = history & countermoves persist between moves of a game
//  32 = continuation history (1 and 2 plies back)         64 = capture history
// 128 = history pruning of quiet moves                   256 = singular extensions
// 512 = cutNode-aware LMR                                1024 = dynamic time management
// 2048 = account for the initial double push in clear passed-pawn races
// 4096 = spend more of the available clock on the current move
// 8192 = connected-pawn structure bonus
// 16384 = x-ray exposure and absolute-pin penalties
// 32768 = passed-pawn blockability and king-interception scoring
// --- v09 search additions (on by default since FEAT_DEFAULT = 2047 + 65536 + 131072 + 262144 = 460799) ---
// 65536 = static-eval correction history (indexed by pawn structure)
// 131072 = use a compatible TT score instead of the static eval in RFP / null move / futility
// 262144 = ProbCut (non-PV, depth >= 5)
// 524288 = compare the primary and strongest alternative root moves one ply deeper when ahead
// (16384 = x-ray penalties is ignored while the NNUE is in use; set FEATURES=2047 to get the exact v08 search back.)
constexpr int FEAT_DEFAULT = 460799;
constexpr int FEAT_MAX = 1048575;
constexpr int FEAT_ROOT_VERIFY = 524288;
int g_feat = FEAT_DEFAULT;
int g_aggression = 0;  // Mikhail Tal king-attacking personality (0 = neutral, 100 = Tal, up to 200)
int g_moreComplex = 0; // Anti-liquidation / keep-tension personality (0 = neutral, 100 = max complexity)
int g_rapidAttack = 0; // Search-level LMR reduction for wing-pawn storms & king-zone attacks (0..100)

// Scar Memory (Anti-Repeat Hash): stores historical (Board::key, Move) positions where the engine
// previously lost or allowed an unfavorable draw, applying a bounded root penalty so traps are never repeated.
struct ScarEntry {
    U64 key = 0;
    uint8_t from = 0, to = 0, promo = 0;
    int16_t penalty = 0;
};
std::vector<ScarEntry> g_scars;
std::string g_scarInfo = "ScarFile: disabled";

bool loadScarFile(const std::string& path) {
    g_scars.clear();
    if (path.empty() || path == "<empty>") {
        g_scarInfo = "ScarFile: disabled";
        return true;
    }
    std::ifstream f(path);
    if (!f) {
        g_scarInfo = "ScarFile load FAILED: " + path;
        return false;
    }
    const CastleInfo savedCastle = g_castle;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t p1 = line.find('|');
        const size_t p2 = (p1 == std::string::npos) ? std::string::npos : line.find('|', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) continue;
        std::string fen = line.substr(0, p1);
        std::string uci = line.substr(p1 + 1, p2 - p1 - 1);
        int pen = 0;
        try { pen = std::stoi(line.substr(p2 + 1)); } catch (...) { continue; }
        if (pen <= 0) continue;
        // Accept either 4-field or full 6-field FENs (Board::key depends only on fields 1..4).
        int spaces = 0;
        for (char ch : fen) if (ch == ' ') spaces++;
        if (spaces == 3) fen += " 0 1";
        Board b;
        if (!b.setFen(fen)) continue;
        MoveList ml;
        b.genLegal(ml);
        for (int i = 0; i < ml.n; i++) {
            if (moveStr(ml.m[i]) == uci) {
                ScarEntry se;
                se.key = b.key;
                se.from = ml.m[i].from;
                se.to = ml.m[i].to;
                se.promo = ml.m[i].promo;
                se.penalty = (int16_t)std::max(1, std::min(120, pen));
                g_scars.push_back(se);
                break;
            }
        }
    }
    g_castle = savedCastle;
    g_scarInfo = "ScarFile loaded: " + path + " (" + std::to_string(g_scars.size()) + " scars)";
    return true;
}

constexpr int HIST_MAX = 16384;
template <class T> inline void updateHist(T& h, int bonus) { h = (T)(h + bonus - (int)h * std::abs(bonus) / HIST_MAX); }

// Lazy SMP: helper threads search the same position with their own heuristics but share the TT.
std::atomic<bool> g_helperStop{false};
std::atomic<U64> g_helperNodes{0};

struct alignas(64) Search {
    U64 nodes = 0, nodeLimit = ~0ULL;
    bool stopped = false, verbose = true, isHelper = false;
    bool rootVerification = false, rootVerified = false;
    bool rootMovesRestricted = false;
    bool syzygyRestricted = false;
    std::vector<Move> rootMoves;
    struct RootMoveScore { Move move; int score; };
    std::vector<RootMoveScore> rootMoveScores, completedRootScores;
    int rootColor = WHITE;
    int helperId = 0;
    std::chrono::steady_clock::time_point t0;
    double hardMs = 1e18;
    struct KeyStack {
        U64 data[1024];
        int n = 0;
        void clear() { n = 0; }
        int size() const { return n; }
        void push_back(U64 k) { if (n < 1024) data[n++] = k; }
        void pop_back() { if (n > 0) n--; }
        U64 operator[](int i) const { return data[i]; }
        KeyStack& operator=(std::initializer_list<U64> il) {
            n = 0;
            for (U64 k : il) push_back(k);
            return *this;
        }
        KeyStack& operator=(const KeyStack& o) = default;
        KeyStack& operator=(const std::vector<U64>& v) { n = 0; for (U64 k : v) push_back(k); return *this; }
    };
    KeyStack keys;  // position keys: game history + current search path
    TT ownTT;
    TT* tt = &ownTT;        // helpers point this at the main search's table
    Move killers[MAX_PLY + 2][2];
    int16_t hist[2][64][64];
    int16_t contHist[12][64][6][64]; // [prevColor*6 + prevPiece][prev to][piece][to]
    int16_t capHist[2][6][64][6];    // [stm][piece][to][victim]
    int16_t corrHist[2][16384];      // eval correction in 1/16 cp: [side to move][pawn-structure hash]
    int16_t minorCorr[2][16384];     // [side to move][minor-piece + king hash]
    int16_t nonPawnCorr[2][2][16384]; // [side to move][piece color][non-pawn hash]
    int16_t prevCorr[2][6][64];      // [side to move][prev piece][prev to]
    int16_t prev2Corr[2][6][64];     // [side to move][2-ply prev piece][2-ply prev to]
    Move counter[2][64][64];         // refutation of opponent's previous move [stm][from][to]
    int evalStack[MAX_PLY + 4];      // static eval per ply (-INF while in check): used for "improving"
    int dblExt[MAX_PLY + 4] = {};    // double-extension count along current search path
    int mvPiece[MAX_PLY + 4], mvTo[MAX_PLY + 4];  // piece / target square of the move made at each ply (NO_PIECE = null)
    int completedDepth = 0, completedScore = -INF;
    Move completedMove;
    U64 rootNodes[64][64];           // nodes spent below each root move in the current iteration
    U64 prevRootNodes[64][64] = {};  // subtree effort from previous completed root depth (policy/effort prior)
    int16_t rootScar[64][64][6] = {}; // scar-memory penalty at root [from][to][promo] (negative cp)
    int rootDepth = 0, rootKeyIdx = 0, minNmpPly = 0;
    Move pv[MAX_PLY + 2][MAX_PLY + 2];
    int pvLen[MAX_PLY + 2];
    Move iterBest, pvMove;
    struct AccNode {
        const Board* bd = nullptr;
        Move mv;
        bool isNull = false, valid = false;
        uint32_t gen = 0;
        bool bValid[2] = {false, false};
        uint32_t bGen[2] = {0, 0};
        bool b2Valid[2] = {false, false};
        uint32_t b2Gen[2] = {0, 0};
    };
    AccNode ast[MAX_PLY + 8];       // compact per-ply accumulator metadata
    Acc accStack[MAX_PLY + 8];      // primary NNUE accumulator stack
    Acc acc2Stack[MAX_PLY + 8];     // secondary NNUE accumulator stack (cold in single-net mode)
    struct FinnyEntry {
        alignas(64) int16_t v[NN_MAXH];
        U64 pc[2][6] = {};
        uint32_t gen = 0;
    };
    FinnyEntry finny[2][2][NN_MAX_BUCKETS];
    FinnyEntry finny2[2][2][NN_MAX_BUCKETS];
    struct HKPFinnyEntry {
        alignas(64) int16_t v[256];
        U64 pc[2][5] = {};
        uint32_t gen = 0;
    };
    HKPFinnyEntry finnyHKP[2][64];
    int lastRootColor = -1;
    int rootBest = -INF;
    int lastScore = 0;  // score (side-to-move view) of the last completed iteration
    bool hasPv = false;
    bool wasPonder = false;
    std::string lastInfoLine;

    Search() { clearHeuristics(); }

    double elapsedMs() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    double clockElapsedMs() const {
        if (!wasPonder) return elapsedMs();
        if (g_pondering.load(std::memory_order_relaxed)) return 0.0;
        const int64_t hitNs = g_ponderHitNs.load(std::memory_order_acquire);
        if (hitNs <= 0) return 0.0;
        return std::max(0.0, (double)(nowSteadyNs() - hitNs) * 1e-6);
    }
    int drawScore(const Board&) const { return 0; }
    void checkTime() {
        if (isHelper) g_helperNodes.fetch_add(1024, std::memory_order_relaxed);
        if (g_stop.load(std::memory_order_relaxed) || (isHelper && g_helperStop.load(std::memory_order_relaxed)) ||
            nodes >= nodeLimit || clockElapsedMs() >= hardMs)
            stopped = true;
    }

    void ensureAcc(int ply, const Board& b) {
        AccNode& n = ast[ply];
        if (n.valid && n.gen == g_nnGen) return;
        if (ply > 0 && ast[ply - 1].bd) {
            ensureAcc(ply - 1, *ast[ply - 1].bd);
            const AccNode& p = ast[ply - 1];
            if (n.isNull) accCopy(accStack[ply - 1], accStack[ply]);
            else accCopyAndApply(accStack[ply - 1], accStack[ply], *p.bd, n.mv);  // fused copy + delta, single pass
        } else {
            accRefresh(accStack[ply], b);
        }
        n.valid = true; n.gen = g_nnGen;
    }
    void finnyRefreshPersp(FinnyEntry (&cache)[2][2][NN_MAX_BUCKETS], const BucketedNNUE& n,
                           int16_t* __restrict dst, const Board& b, int bucket, bool mirror, int persp) {
        const int h = n.h;
        FinnyEntry& fe = cache[persp][mirror ? 1 : 0][bucket];
        if (fe.gen != g_nnGen) {
            std::memcpy(fe.v, n.b1.data(), (size_t)h * sizeof(int16_t));
            std::memset(fe.pc, 0, sizeof fe.pc);
            fe.gen = g_nnGen;
        }
        const int16_t* w1 = n.w1.data();
        const int16_t* addRows[32];
        const int16_t* subRows[32];
        int nAdd = 0, nSub = 0;
        for (int color = 0; color < 2; color++) {
            for (int piece = 0; piece < 6; piece++) {
                const U64 curBB = b.pc[color][piece];
                const U64 oldBB = fe.pc[color][piece];
                if (curBB == oldBB) continue;
                U64 added = curBB & ~oldBB;
                U64 removed = oldBB & ~curBB;
                while (added) {
                    const int sq = popLsb(added);
                    addRows[nAdd++] = w1 + bucketedIdx(bucket, mirror, color, piece, sq, persp) * h;
                }
                while (removed) {
                    const int sq = popLsb(removed);
                    subRows[nSub++] = w1 + bucketedIdx(bucket, mirror, color, piece, sq, persp) * h;
                }
                fe.pc[color][piece] = curBB;
            }
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (BITCHESS_HAS_AVX2 && (h % 16 == 0)) {
            if (nAdd > 0 || nSub > 0) finnyApplyAndCopyAVX2(fe.v, dst, addRows, nAdd, subRows, nSub, h);
            else std::memcpy(dst, fe.v, (size_t)h * sizeof(int16_t));
            return;
        }
#endif
        for (int k = 0; k < nAdd; k++)
            for (int i = 0; i < h; i++) fe.v[i] = (int16_t)(fe.v[i] + addRows[k][i]);
        for (int k = 0; k < nSub; k++)
            for (int i = 0; i < h; i++) fe.v[i] = (int16_t)(fe.v[i] - subRows[k][i]);
        std::memcpy(dst, fe.v, (size_t)h * sizeof(int16_t));
    }

    void ensureBucketedPersp(int ply, const Board& b, int persp, const BucketedNNUE& net,
                             FinnyEntry (&cache)[2][2][NN_MAX_BUCKETS], bool second) {
        AccNode& target = ast[ply];
        bool& targetValid = second ? target.b2Valid[persp] : target.bValid[persp];
        uint32_t& targetGen = second ? target.b2Gen[persp] : target.bGen[persp];
        if (targetValid && targetGen == g_nnGen) return;
        int bucket; bool mirror;
        kingBucketInfo(b, persp, bucket, mirror, net.kingBuckets);
        int start = ply;
        while (start > 0 && ast[start - 1].bd != nullptr) {
            const Board& par = *ast[start - 1].bd;
            if (!ast[start].isNull && par.stm == persp && par.mb[ast[start].mv.from] == KING) {
                int pBucket; bool pMirror;
                kingBucketInfo(par, persp, pBucket, pMirror, net.kingBuckets);
                if (pBucket != bucket || pMirror != mirror) break;
            }
            start--;
            const bool valid = second ? ast[start].b2Valid[persp] : ast[start].bValid[persp];
            const uint32_t gen = second ? ast[start].b2Gen[persp] : ast[start].bGen[persp];
            if (valid && gen == g_nnGen) break;
        }
        const bool startValid = second ? ast[start].b2Valid[persp] : ast[start].bValid[persp];
        const uint32_t startGen = second ? ast[start].b2Gen[persp] : ast[start].bGen[persp];
        if (!(startValid && startGen == g_nnGen)) {
            const Board& sb = (start == ply) ? b : *ast[start].bd;
            Acc& startAcc = second ? acc2Stack[start] : accStack[start];
            finnyRefreshPersp(cache, net, startAcc.v[persp], sb, bucket, mirror, persp);
            bool& valid = second ? ast[start].b2Valid[persp] : ast[start].bValid[persp];
            uint32_t& gen = second ? ast[start].b2Gen[persp] : ast[start].bGen[persp];
            valid = true;
            gen = g_nnGen;
        }
        const size_t bytes = (size_t)net.h * sizeof(int16_t);
        for (int k = start + 1; k <= ply; k++) {
            Acc& childAcc = second ? acc2Stack[k] : accStack[k];
            Acc& parentAcc = second ? acc2Stack[k - 1] : accStack[k - 1];
            if (ast[k].isNull) {
                std::memcpy(childAcc.v[persp], parentAcc.v[persp], bytes);
            } else {
                bucketedCopyAndApplyPersp(net, parentAcc.v[persp], childAcc.v[persp],
                                          *ast[k - 1].bd, ast[k].mv, bucket, mirror, persp);
            }
            bool& valid = second ? ast[k].b2Valid[persp] : ast[k].bValid[persp];
            uint32_t& gen = second ? ast[k].b2Gen[persp] : ast[k].bGen[persp];
            valid = true;
            gen = g_nnGen;
        }
    }

    void finnyRefreshHKP(int16_t* __restrict dst, const Board& b, int ksqO, int persp) {
        const HKP64NNUE& n = g_hkp64;
        constexpr int h = 256;
        HKPFinnyEntry& fe = finnyHKP[persp][ksqO];
        if (fe.gen != g_nnGen) {
            std::memcpy(fe.v, n.ftB.data(), (size_t)h * sizeof(int16_t));
            std::memset(fe.pc, 0, sizeof fe.pc);
            fe.gen = g_nnGen;
        }
        const int16_t* ftW = n.ftW.data();
        for (int color = 0; color < 2; color++) {
            for (int piece = 0; piece < 5; piece++) {
                const U64 curBB = b.pc[color][piece];
                const U64 oldBB = fe.pc[color][piece];
                if (curBB == oldBB) continue;
                U64 added = curBB & ~oldBB;
                U64 removed = oldBB & ~curBB;
                while (added) {
                    const int sq = popLsb(added);
                    const int16_t* __restrict row = ftW + hkp64Idx(ksqO, color, piece, sq, persp) * h;
#if defined(__x86_64__) || defined(_M_X64)
                    if (g_hasAVX2) accAddRowAVX2(fe.v, row, h);
                    else
#endif
                        for (int i = 0; i < h; i++) fe.v[i] = (int16_t)(fe.v[i] + row[i]);
                }
                while (removed) {
                    const int sq = popLsb(removed);
                    const int16_t* __restrict row = ftW + hkp64Idx(ksqO, color, piece, sq, persp) * h;
#if defined(__x86_64__) || defined(_M_X64)
                    if (g_hasAVX2) accSubRowAVX2(fe.v, row, h);
                    else
#endif
                        for (int i = 0; i < h; i++) fe.v[i] = (int16_t)(fe.v[i] - row[i]);
                }
                fe.pc[color][piece] = curBB;
            }
        }
        std::memcpy(dst, fe.v, (size_t)h * sizeof(int16_t));
    }

    void ensureHKPPersp(int ply, const Board& b, int persp) {
        AccNode& target = ast[ply];
        if (target.bValid[persp] && target.bGen[persp] == g_nnGen) return;
        const int ksqO = hkpKingSq(b, persp);
        int start = ply;
        while (start > 0 && ast[start - 1].bd != nullptr) {
            const Board& par = *ast[start - 1].bd;
            if (!ast[start].isNull && par.stm == persp && par.mb[ast[start].mv.from] == KING) break;
            start--;
            if (ast[start].bValid[persp] && ast[start].bGen[persp] == g_nnGen) break;
        }
        if (!(ast[start].bValid[persp] && ast[start].bGen[persp] == g_nnGen)) {
            const Board& sb = (start == ply) ? b : *ast[start].bd;
            finnyRefreshHKP(accStack[start].v[persp], sb, ksqO, persp);
            ast[start].bValid[persp] = true;
            ast[start].bGen[persp] = g_nnGen;
        }
        constexpr size_t bytes = 256 * sizeof(int16_t);
        for (int k = start + 1; k <= ply; k++) {
            if (ast[k].isNull) {
                std::memcpy(accStack[k].v[persp], accStack[k - 1].v[persp], bytes);
            } else {
                hkpCopyAndApplyPersp(accStack[k - 1].v[persp], accStack[k].v[persp],
                                     *ast[k - 1].bd, ast[k].mv, ksqO, persp);
            }
            ast[k].bValid[persp] = true;
            ast[k].bGen[persp] = g_nnGen;
        }
    }

    int eval(const Board& b, int ply, int16_t cachedRaw = TT_NO_EVAL, int16_t* outRaw = nullptr) {
        if (!g_useNNUE) {
            if (outRaw) *outRaw = TT_NO_EVAL;
            const int connected = (g_feat & 8192) ? connectedPawnScore(b) : 0;
            const int defense = tacticalDefenseScore(b);
            return evaluateHCE(b) + (b.stm == WHITE ? connected + defense : -connected - defense);
        }
        if (insufficientMaterial(b)) {
            if (outRaw) *outRaw = 0;
            return 0;
        }
        int nnueScore;
        if (cachedRaw != TT_NO_EVAL) {
            nnueScore = cachedRaw;
        } else if (g_useHKP64) {
            ensureHKPPersp(ply, b, WHITE);
            ensureHKPPersp(ply, b, BLACK);
            nnueScore = hkp64Out(accStack[ply].v[b.stm], accStack[ply].v[b.stm ^ 1]);
#ifdef NNUE_CHECK
            const int ref = nnueEvalFull(b);
            if (nnueScore != ref) {
                std::cerr << "HKP64 NNUE MISMATCH at ply " << ply << ": got " << nnueScore << " expected " << ref << "\n";
                std::abort();
            }
#endif
        } else if (g_useNNUE768 || (g_useBucketedNNUE && !g_bucketedNNUE.int16Safe)) {
            nnueScore = nnueEvalFull(b);
        } else if (g_useBucketedNNUE) {
            ensureBucketedPersp(ply, b, WHITE, g_bucketedNNUE, finny, false);
            ensureBucketedPersp(ply, b, BLACK, g_bucketedNNUE, finny, false);
            const int primary = bucketedOut(accStack[ply].v[b.stm],
                                            accStack[ply].v[b.stm ^ 1], b, g_bucketedNNUE);
            if (g_useBucketedNNUE2) {
                ensureBucketedPersp(ply, b, WHITE, g_bucketedNNUE2, finny2, true);
                ensureBucketedPersp(ply, b, BLACK, g_bucketedNNUE2, finny2, true);
                const int secondary = bucketedOut(acc2Stack[ply].v[b.stm],
                                                  acc2Stack[ply].v[b.stm ^ 1], b, g_bucketedNNUE2);
                nnueScore = averageNNUE(primary, secondary);
            } else {
                nnueScore = primary;
            }
#ifdef NNUE_CHECK
            const int ref = nnueEvalFull(b);
            if (nnueScore != ref) {
                std::cerr << "BUCKETED NNUE MISMATCH at ply " << ply << ": got " << nnueScore << " expected " << ref << "\n";
                std::abort();
            }
#endif
        } else {
            ensureAcc(ply, b);
#ifdef NNUE_CHECK
            if (nnueOut(accStack[ply].v[b.stm], accStack[ply].v[b.stm ^ 1]) != nnueEvalFull(b)) {
                std::cerr << "NNUE MISMATCH at ply " << ply << "\n";
                std::abort();
            }
#endif
            nnueScore = nnueOut(accStack[ply].v[b.stm], accStack[ply].v[b.stm ^ 1]);
        }
        if (outRaw) *outRaw = (int16_t)std::max(-30000, std::min(30000, nnueScore));
        int sc = nnueScore;
        if (g_useHKP64 && g_hkpMatAnchor > 0) {
            const int us = b.stm, them = us ^ 1;
            const int mat = 20 * (popcount(b.pc[us][PAWN]) - popcount(b.pc[them][PAWN])) +
                            65 * (popcount(b.pc[us][KNIGHT]) - popcount(b.pc[them][KNIGHT])) +
                            68 * (popcount(b.pc[us][BISHOP]) - popcount(b.pc[them][BISHOP])) +
                            115 * (popcount(b.pc[us][ROOK]) - popcount(b.pc[them][ROOK])) +
                            240 * (popcount(b.pc[us][QUEEN]) - popcount(b.pc[them][QUEEN]));
            sc += (mat * g_hkpMatAnchor) / 100;
        }
        // Conversion Ratchet & Endgame Drawishness Shield ("Khóa tốt cuối"):
        // - Prevents trading the last pawn into dead-drawn pawnless endgames (KR vs KN/KB, KRN/KRB vs KR, KQN/KQB vs KQ)
        //   when ahead, while encouraging sacrificing for the opponent's last pawn when defending from behind!
        // - Scales down pure/rook opposite-colored bishop endgames where 1-pawn advantages are fortress draws.
        if (std::abs(sc) >= 24 && std::abs(sc) < 900) {
            const int win = (sc > 0) ? b.stm : (b.stm ^ 1);
            const int lose = win ^ 1;
            const int winPawns = popcount(b.pc[win][PAWN]);
            if (winPawns == 0) {
                const int wMat = 3 * popcount(b.pc[win][KNIGHT] | b.pc[win][BISHOP]) +
                                 5 * popcount(b.pc[win][ROOK]) + 9 * popcount(b.pc[win][QUEEN]);
                const int lMat = 3 * popcount(b.pc[lose][KNIGHT] | b.pc[lose][BISHOP]) +
                                 5 * popcount(b.pc[lose][ROOK]) + 9 * popcount(b.pc[lose][QUEEN]);
                if (wMat == 6 && lMat == 0 && popcount(b.pc[win][KNIGHT]) == 2 && b.pc[lose][PAWN] == 0) {
                    sc /= 16;  // KNN vs K cannot force checkmate
                } else if (lMat > 0 && wMat - lMat <= 3) {
                    if (wMat == 5 && lMat == 3 && b.pc[lose][PAWN] == 0) sc /= 8;
                    else sc /= 4;
                }
            } else if (winPawns <= 4 &&
                       popcount(b.pc[WHITE][BISHOP]) == 1 && popcount(b.pc[BLACK][BISHOP]) == 1) {
                constexpr U64 DARK_SQ = 0xAA55AA55AA55AA55ULL;
                if (((b.pc[WHITE][BISHOP] & DARK_SQ) != 0) != ((b.pc[BLACK][BISHOP] & DARK_SQ) != 0)) {
                    const U64 otherPieces = b.pc[WHITE][KNIGHT] | b.pc[BLACK][KNIGHT] |
                                            b.pc[WHITE][QUEEN]  | b.pc[BLACK][QUEEN];
                    const int pawnDiff = winPawns - popcount(b.pc[lose][PAWN]);
                    if (!otherPieces && !(b.pc[WHITE][ROOK] | b.pc[BLACK][ROOK]) && pawnDiff <= 2) {
                        sc /= 2;
                    } else if (!otherPieces && popcount(b.pc[WHITE][ROOK]) == 1 &&
                               popcount(b.pc[BLACK][ROOK]) == 1 && pawnDiff <= 1) {
                        sc = (sc * 3) / 4;
                    }
                }
            }
        }
        // Eval-aware Active Attacking & Anti-Passivity tie-breaker (O(1) bitmask ops, zero loops):
        // - When not yet ahead or behind (rootEval <= 50), boost attacking/activity pressure (up to 16 cp).
        // - Between +1.50 and +3.00, smoothly taper aggression down; above +3.00, drop aggression to 0 to convert cleanly.
        const int rootEval = (b.stm == rootColor) ? sc : -sc;
        if (g_aggression > 0 && rootEval > -600 && rootEval < 100) {
            const int effAggr = (rootEval <= 30) ? g_aggression
                              : (rootEval < 60)  ? (g_aggression * 3) / 4
                                                 : (g_aggression * (100 - rootEval)) / 40;
            const int us = rootColor, them = us ^ 1;
            const int wk = lsb(b.pc[us][KING]), ek = lsb(b.pc[them][KING]);
            const int wf = wk & 7, ef = ek & 7;
            const bool ourKingSafe = (wf <= 2 || wf >= 5) && popcount(shieldMask[us][wk] & b.pc[us][PAWN]) >= 2;
            const U64 enemyHalf = (us == WHITE) ? 0xFFFFFFFF00000000ULL : 0x00000000FFFFFFFFULL;
            const U64 ourBackRank = (us == WHITE) ? 0x00000000000000FFULL : 0xFF00000000000000ULL;
            const U64 ourPieces = b.occ[us] ^ b.pc[us][PAWN] ^ b.pc[us][KING];
            int dyn = 0;
            if (ourKingSafe || rootEval < 0)
                dyn += popcount(ourPieces & enemyHalf) * 2 - popcount(ourPieces & ourBackRank);
            if (ourKingSafe) {
                if (b.pc[us][QUEEN] && (ef <= 2 || ef >= 5)) {
                    const int broken = std::max(0, 3 - popcount(shieldMask[them][ek] & b.pc[them][PAWN]));
                    dyn += broken * 3;
                }
                if ((wf <= 2 && ef >= 5) || (wf >= 5 && ef <= 2)) {
                    const U64 wingPawns = b.pc[us][PAWN] & (fileMask[ef] | adjFileMask[ef]);
                    const U64 rank56 = (us == WHITE) ? 0x00FFFF0000000000ULL : 0x0000000000FFFF00ULL;
                    dyn += popcount(wingPawns & rank56) * 3;
                }
            }
            if (dyn != 0) {
                const int cap = (rootEval <= 50) ? 16 : 12;
                const int activeBonus = (std::max(-4, std::min(dyn, cap)) * effAggr) / 100;
                sc += (b.stm == rootColor) ? activeBonus : -activeBonus;
            }
        }
        // MoreComplex: anti-liquidation & tension keeper in balanced/slightly-better positions (-120..+80 cp).
        // Smoothly tapers at both ends (-120..-60 and +40..+80) to avoid step discontinuities, and drops to 0 when winning >= +80 cp.
        if (g_moreComplex > 0 && rootEval > -120 && rootEval < 80) {
            const int effComp = (rootEval < -60) ? (g_moreComplex * (rootEval + 120)) / 60
                              : (rootEval <= 40) ? g_moreComplex
                                                 : (g_moreComplex * (80 - rootEval)) / 40;
            const U64 queens = b.pc[WHITE][QUEEN] | b.pc[BLACK][QUEEN];
            const U64 nonPawnPieces = (b.all ^ b.pc[WHITE][PAWN] ^ b.pc[BLACK][PAWN] ^ b.pc[WHITE][KING] ^ b.pc[BLACK][KING]);
            const int nQueens = popcount(queens);
            const int nMinorsRooks = popcount(nonPawnPieces) - nQueens;
            int comp = (nQueens == 2 ? 8 : 0) + std::min(14, (nMinorsRooks * 3) / 2);
            const int wk2 = lsb(b.pc[WHITE][KING]) & 7, bk2 = lsb(b.pc[BLACK][KING]) & 7;
            if ((wk2 <= 2 && bk2 >= 5) || (wk2 >= 5 && bk2 <= 2)) comp += 4;
            const int compBonus = (std::min(24, comp) * effComp) / 100;
            sc += (b.stm == rootColor) ? compBonus : -compBonus;
        }
        // Endgame Mop-Up: ONLY when overwhelmingly ahead (|sc| > 550) in low-piece endings (<= 8 pieces),
        // gently herding the losing King to the edge/corner without distorting close 1-pawn Rook endgames.
        if (std::abs(sc) > 550) {
            const int pieces = popcount(b.all);
            if (pieces <= 8) {
                const int win = (sc > 0) ? b.stm : (b.stm ^ 1);
                const int lose = win ^ 1;
                const int wk = lsb(b.pc[win][KING]), lk = lsb(b.pc[lose][KING]);
                const int wf = wk & 7, wr = wk >> 3, lf = lk & 7, lr = lk >> 3;
                const int edgeDist = std::max(3 - lf, lf - 4) + std::max(3 - lr, lr - 4);
                const int kDist = std::abs(wf - lf) + std::abs(wr - lr);
                const int rawMop = edgeDist * 4 + (14 - kDist) * 2;
                const int ramp = std::min(std::abs(sc) - 550, 300);
                const int mop = (rawMop * ramp) / 300;
                sc += (sc > 0) ? mop : -mop;
            }
        }
        // Smooth Stockfish-style fifty-move dampening without an abrupt cliff at half == 18.
        if (b.half > 0) sc = sc * (200 - std::min(b.half, 100)) / 200;
        return sc;
    }
    void setChild(int ply, const Move& m, bool isNull) {  // describe how ply+1 follows from ply
        AccNode& c = ast[ply + 1];
        c.valid = false;
        c.bValid[0] = false; c.bValid[1] = false;
        c.b2Valid[0] = false; c.b2Valid[1] = false;
        c.mv = m; c.isNull = isNull;
    }

    bool isRepetition(const Board& b) const {
        if (b.half < 4) return false;
        const int n = keys.size();
        int hits = 0;
        for (int i = n - 5; i >= 0 && i >= n - 1 - b.half; i -= 2) {
            if (keys[i] == b.key) {
                if (i >= rootKeyIdx) return true;  // 2-fold cycle strictly inside the search tree
                if (++hits >= 2) return true;      // true 3-fold repetition against pre-root history
            }
        }
        return false;
    }

    void clearHeuristics() {
        std::fill(&hist[0][0][0], &hist[0][0][0] + 2 * 64 * 64, (int16_t)0);
        std::fill(&contHist[0][0][0][0], &contHist[0][0][0][0] + 12 * 64 * 6 * 64, (int16_t)0);
        std::fill(&capHist[0][0][0][0], &capHist[0][0][0][0] + 2 * 6 * 64 * 6, (int16_t)0);
        for (auto& side : counter) for (auto& row : side) for (auto& mv : row) mv = Move();
        std::fill(&corrHist[0][0], &corrHist[0][0] + 2 * 16384, (int16_t)0);
        std::fill(&minorCorr[0][0], &minorCorr[0][0] + 2 * 16384, (int16_t)0);
        std::fill(&nonPawnCorr[0][0][0], &nonPawnCorr[0][0][0] + 2 * 2 * 16384, (int16_t)0);
        std::fill(&prevCorr[0][0][0], &prevCorr[0][0][0] + 2 * 6 * 64, (int16_t)0);
        std::fill(&prev2Corr[0][0][0], &prev2Corr[0][0][0] + 2 * 6 * 64, (int16_t)0);
    }

    int scoreMove(const Board& b, const Move& m, int ply, const Move* tm = nullptr, const Move* cm = nullptr,
                  const int16_t (*c1)[64] = nullptr, const int16_t (*c2)[64] = nullptr,
                  const int16_t (*c4)[64] = nullptr, U64 enemyPawnAtt = 0) const {
        static const int ord[6] = {1, 3, 3, 5, 9, 10};
        if (ply == 0 && hasPv && sameMove(m, pvMove)) return 3000000;
        if (tm && sameMove(m, *tm)) return 2000000;
        if (m.flags & (F_CAPTURE | F_EP)) {
            int victim = (m.flags & F_EP) ? PAWN : b.mb[m.to];
            int mover = b.mb[m.from];
            int mvv = ord[victim] * 100 - ord[mover];
            if (g_feat & 64) mvv += capHist[b.stm][mover][m.to][victim] / g_capHistOrdDiv;
            // Defer see_ge() until pick-time; 1,000,000 band cleanly separates captures from all quiets.
            return 1000000 + mvv + (m.promo ? 50000 : 0);
        }
        if (m.promo) return 900000 + m.promo;
        if (sameMove(m, killers[ply][0])) return 800000;
        if (sameMove(m, killers[ply][1])) return 790000;
        if (cm && sameMove(m, *cm)) return 780000;
        const int p = b.mb[m.from];
        int s = hist[b.stm][m.from][m.to];
        if (c1) s += c1[p][m.to];
        if (c2) s += c2[p][m.to];
        if (c4) s += c4[p][m.to] / 2;
        if (enemyPawnAtt && p != PAWN && p != KING) {
            if (enemyPawnAtt & bit(m.to)) s -= 8000;
            else if (enemyPawnAtt & bit(m.from)) s += 4000;
        }
        if (ply == 0 && rootDepth >= 3)
            s += (int)std::min<U64>(prevRootNodes[m.from][m.to] / 256, 40000);
        return s;
    }

    static inline int pawnIdx(const Board& b) { return (int)(b.pawnKey & 16383); }
    static inline int minorIdx(const Board& b) { return (int)(b.minorKey & 16383); }
    static inline int nonPawnIdx(const Board& b, int c) { return (int)(b.nonPawnKey[c] & 16383); }
    int evalCorrection(const Board& b, int ply) const {
        int raw = 2 * (int)corrHist[b.stm][pawnIdx(b)] +
                  (int)minorCorr[b.stm][minorIdx(b)] +
                  (int)nonPawnCorr[b.stm][WHITE][nonPawnIdx(b, WHITE)] +
                  (int)nonPawnCorr[b.stm][BLACK][nonPawnIdx(b, BLACK)];
        if (ply >= 1 && mvPiece[ply - 1] != NO_PIECE)
            raw += (int)prevCorr[b.stm][mvPiece[ply - 1]][mvTo[ply - 1]];
        if (ply >= 2 && mvPiece[ply - 2] != NO_PIECE)
            raw += (int)prev2Corr[b.stm][mvPiece[ply - 2]][mvTo[ply - 2]];
        return std::max(-g_corrClamp, std::min(g_corrClamp, raw / g_corrDiv));
    }

    static void pickBest(MoveList& ml, int* sc, int i) {
        int bi = i;
        for (int j = i + 1; j < ml.n; j++) if (sc[j] > sc[bi]) bi = j;
        std::swap(ml.m[i], ml.m[bi]);
        std::swap(sc[i], sc[bi]);
    }

    static bool hasAnyLegalMove(const Board& b, const Board::PinCheckInfo& ci) {
        MoveList allMoves;
        b.genPseudo(allMoves);
        for (int k = 0; k < allMoves.n; k++) {
            if (b.isLegal(allMoves.m[k], ci)) return true;
        }
        return false;
    }

    // Quiescence: captures/promotions at all qplies, plus non-losing quiet checks when verifying Razoring (`verifyChecks`)
    // so Queen/Rook sacrifices leading to quiet checkmates (e.g. 1.Qb8+! Nxb8 2.Rd8#) are never razored away at depth 1-3!
    int qsearch(const Board& b, int alpha, int beta, int ply, bool verifyChecks = false, bool knownNotCheck = false) {
        pvLen[ply] = ply;
        ast[ply].bd = &b;
        if ((nodes++ & 1023) == 0) checkTime();
        if (stopped) return 0;
        const bool check = knownNotCheck ? false : b.inCheck(b.stm);
        if (!knownNotCheck) {
            if (ply > 0) {
                if (isRepetition(b)) return drawScore(b);
                if (b.half >= 100) {
                    if (!check) return drawScore(b);
                    MoveList lm; b.genLegal(lm);
                    return lm.n == 0 ? -MATE + ply : drawScore(b);
                }
            }
            if (insufficientMaterial(b)) return drawScore(b);
        }
        if (ply >= MAX_PLY) {
            MoveList legal;
            b.genLegal(legal);
            if (legal.n == 0) return check ? -MATE + ply : drawScore(b);
            return eval(b, ply);
        }
        const int alphaOrig = alpha;
        const bool isPv = beta - alpha > 1;
        Move ttMove, bestMove;
        bool hasTT = false, ttPv = isPv;
        int16_t ttRawEval = TT_NO_EVAL, rawEv = TT_NO_EVAL;
        if (g_feat & 8) {
            TTEntry te;
            if (tt->probe(b.key, te)) {
                ttMove = te.move;
                hasTT = ttMove.from != ttMove.to;
                ttRawEval = te.rawEval;
                ttPv = ttPv || ((te.gf & 0x80) != 0);
                if (!isPv && !verifyChecks && b.half < 90) {
                    int s = fromTT(te.score, ply);
                    int fl = te.gf & 3;
                    if (fl == TT_EXACT || (fl == TT_LOWER && s >= beta) || (fl == TT_UPPER && s <= alpha)) return s;
                }
            }
        }
        int best = -INF;
        if (!check) {
            best = eval(b, ply, ttRawEval, &rawEv);
            if (g_feat & 65536) best += evalCorrection(b, ply);
            if (best >= beta) {
                if (popcount(b.all) <= 10 && !hasAnyLegalMove(b, b.computePinInfo(true)))
                    return drawScore(b);
                return best;
            }
            if (best > alpha) alpha = best;
        }
        const Board::PinCheckInfo ci = (verifyChecks && !check) ? b.computePinCheck(true) : b.computePinInfo(!check);
        const bool ttPseudo = hasTT && (check || !isQuiet(ttMove)) && isPseudoLegal(b, ttMove);
        MoveList ml;
        int sc[256];
        bool generated = false;
        int firstIdx = 0;
        auto generateQS = [&]() {
            generated = true;
            b.genPseudo(ml, !check);
            if (ttPseudo) {
                for (int k = 0; k < ml.n; k++)
                    if (sameMove(ml.m[k], ttMove)) { std::swap(ml.m[0], ml.m[k]); break; }
                firstIdx = 1;
            }
            for (int k = firstIdx; k < ml.n; k++) sc[k] = scoreMove(b, ml.m[k], ply);
        };
        int legal = 0;
        for (int i = ttPseudo ? -1 : 0;; i++) {
            Move m;
            if (i < 0) {
                m = ttMove;
            } else {
                if (!generated) generateQS();
                if (i < firstIdx) i = firstIdx;
                if (i >= ml.n) break;
                pickBest(ml, sc, i);
                m = ml.m[i];
            }
            if (!check) {
                if (i >= 0 && sc[i] < 900000) break;  // only non-captures/non-promos remain
                if (isQuiet(m)) continue;
                const int victim = (m.flags & F_EP) ? PAWN : b.mb[m.to];
                const int mover = b.mb[m.from];
                if (!m.promo && SEE_VAL[victim] < SEE_VAL[mover] && !see_ge(b, m, 0)) continue;
                if (!m.promo && best + PIECE_VAL[victim] + g_qsDelta <= alpha) continue;  // delta pruning
            }
            if (!b.isLegal(m, ci)) continue;
            legal++;
            Board c = b;
            c.make(m);
            if (g_feat & 8) tt->prefetch(c.key);
            setChild(ply, m, false);
            mvPiece[ply] = b.mb[m.from]; mvTo[ply] = m.to;
            keys.push_back(c.key);
            int score = -qsearch(c, -beta, -alpha, ply + 1, false);
            keys.pop_back();
            if (stopped) return 0;
            if (score > best) { best = score; bestMove = m; }
            if (score > alpha) { alpha = score; if (alpha >= beta) break; }
        }
        if (verifyChecks && !check && !stopped && alpha < beta) {
            MoveList qml;
            b.genPseudo(qml, false);
            for (int k = 0; k < qml.n; k++) {
                const Move& m = qml.m[k];
                if (!isQuiet(m)) continue;
                if (!b.givesCheck(m, ci)) continue;
                if (!b.isLegal(m, ci)) continue;
                if (!see_ge(b, m, 0)) continue;
                legal++;
                Board c = b;
                c.make(m);
                if (g_feat & 8) tt->prefetch(c.key);
                setChild(ply, m, false);
                mvPiece[ply] = b.mb[m.from]; mvTo[ply] = m.to;
                keys.push_back(c.key);
                int score = -qsearch(c, -beta, -alpha, ply + 1, false);
                keys.pop_back();
                if (stopped) return 0;
                if (score > best) { best = score; bestMove = m; }
                if (score > alpha) { alpha = score; if (alpha >= beta) break; }
            }
        }
        if (legal == 0) {
            if (check) return -MATE + ply;
            if (popcount(b.all) <= 10 && !hasAnyLegalMove(b, ci)) return drawScore(b);
        }
        if (g_feat & 8) {
            int flag = best <= alphaOrig ? TT_UPPER : best >= beta ? TT_LOWER : TT_EXACT;
            tt->store(b.key, flag == TT_UPPER ? Move() : bestMove, toTT(best, ply), 0, flag, ttPv, rawEv);
        }
        return best;
    }

    // `excluded` (singular-extension verification search): that move is skipped and nothing is written to the TT.
    int negamax(const Board& b, int depth, int alpha, int beta, int ply, bool canNull = true, const Move* prev = nullptr,
                bool cutNode = false, Move excluded = Move(), int8_t knownCheck = -1) {
        pvLen[ply] = ply;
        ast[ply].bd = &b;
        if ((nodes++ & 1023) == 0) checkTime();
        if (stopped) return 0;
        const bool hasExcl = excluded.from != excluded.to;
        if (ply == 0) dblExt[0] = 0;
        else if (!hasExcl) dblExt[ply] = dblExt[ply - 1];
        const bool check = (knownCheck >= 0) ? (knownCheck != 0) : b.inCheck(b.stm);
        if (ply > 0) {
            if (isRepetition(b)) return drawScore(b);
            if (b.half >= 100) {
                if (!check) return drawScore(b);
                MoveList lm; b.genLegal(lm);
                return lm.n == 0 ? -MATE + ply : drawScore(b);
            }
        }
        if (insufficientMaterial(b)) return drawScore(b);
        if (ply >= MAX_PLY) {
            MoveList legal;
            b.genLegal(legal);
            if (legal.n == 0) return check ? -MATE + ply : drawScore(b);
            return eval(b, ply);
        }
        if (ply > 0) {  // mate distance pruning: can't do better than mating now / worse than being mated now
            alpha = std::max(alpha, -MATE + ply);
            beta = std::min(beta, MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }
        if (check) depth++;  // check extension
        if (depth <= 0) return qsearch(b, alpha, beta, ply, false, true);

        const int alphaOrig = alpha;
        const bool isPv = beta - alpha > 1;
        Move ttMove;
        bool hasTT = false;
        int ttScore = 0, ttDepth = -1, ttFlag = TT_UPPER;
        bool ttHit = false, ttPv = isPv;
        int16_t ttRawEval = TT_NO_EVAL, rawEv = TT_NO_EVAL;
        {
            TTEntry te;
            if (tt->probe(b.key, te)) {
                ttMove = te.move;
                hasTT = ttMove.from != ttMove.to;
                ttHit = true;
                ttRawEval = te.rawEval;
                ttPv = ttPv || ((te.gf & 0x80) != 0);
                ttScore = fromTT(te.score, ply); ttDepth = te.depth; ttFlag = te.gf & 3;
                if (!hasExcl && ply > 0 && !isPv && b.half < 90 && ttDepth >= depth) {
                    if (ttFlag == TT_EXACT || (ttFlag == TT_LOWER && ttScore >= beta) || (ttFlag == TT_UPPER && ttScore <= alpha))
                        return ttScore;
                }
            }
        }
        // In-tree Syzygy WDL probe. Only where the tables are exact for the game rules: the 50-move clock was just
        // reset, no castling rights and no en-passant square (Fathom's WDL probe requires that). Cursed wins and
        // blessed losses are draws at half == 0 because the 50-move rule is reached before the zeroing move.
        // On PV nodes, we also return immediately on tablebase draws so the PV never hallucinates a +2.50 NNUE score
        // after trading the last pawn into a dead-drawn 5-piece Syzygy endgame!
        if (!hasExcl && ply > 0 && (b.half == 0 || depth >= 4) && b.castling == 0 && b.ep < 0 && syzygyInRange(b)) {
            const unsigned wdl = probeSyzygyWdl(b);
            if (wdl != TB_RESULT_FAILED) {
                const bool isTbDraw = (wdl != TB_WIN && wdl != TB_LOSS);
                if (b.half == 0 || isTbDraw) {
                    if (!isPv) {
                        const int tbScore = wdl == TB_WIN  ?  MATE - MAX_PLY - ply
                                          : wdl == TB_LOSS ? -MATE + MAX_PLY + ply
                                                           : drawScore(b);
                        tt->store(b.key, Move(), toTT(tbScore, ply), std::min(depth + 6, 100), TT_EXACT);
                        return tbScore;
                    } else if (isTbDraw) {
                        return drawScore(b);
                    }
                }
            }
        }
        // Internal iterative reduction: no hash move means this node is probably not important.
        if (!hasTT && depth >= 4 && !check) depth--;

        const bool noMate = beta < MATE - MAX_PLY && alpha > -(MATE - MAX_PLY);
        int staticEval = check ? -INF : eval(b, ply, ttRawEval, &rawEv);
        if ((g_feat & 65536) && !check) staticEval += evalCorrection(b, ply);
        evalStack[ply] = staticEval;
        int pruneEval = staticEval;
        if ((g_feat & 131072) && !check && ttHit && std::abs(ttScore) < MATE - MAX_PLY &&
            (ttFlag == TT_EXACT || (ttFlag == TT_LOWER && ttScore > staticEval) || (ttFlag == TT_UPPER && ttScore < staticEval)))
            pruneEval = ttScore;
        const bool improving = (g_feat & 1) && !check &&
            (ply >= 2 && evalStack[ply - 2] != -INF ? staticEval > evalStack[ply - 2]
           : ply >= 4 && evalStack[ply - 4] != -INF ? staticEval > evalStack[ply - 4]
                                                    : false);
        const bool deepQueenCap = prev && (prev->flags & F_CAPTURE) && b.mb[prev->to] == QUEEN &&
            ((b.stm == WHITE) ? (prev->to >> 3) <= 2 : (prev->to >> 3) >= 5);
        if (!check && !isPv && noMate) {
            // Razoring: static eval is far below alpha at shallow depth -> verify with qsearch (including quiet checks
            // at depth == 1 when the enemy king has <= 3 flight squares so sacrificial mates like 1.Qb8+! Nxb8 2.Rd8# are seen!).
            if (!hasExcl && depth <= 3 && staticEval + g_razorBase + g_razorMult * depth <= alpha) {
                const int oppKsq = lsb(b.pc[b.stm ^ 1][KING]);
                const bool kingBoxed = (depth == 1) && popcount(kingAtt[oppKsq] & ~b.occ[b.stm ^ 1]) <= 3;
                const int rScore = qsearch(b, alpha, alpha + 1, ply, kingBoxed, true);
                if (stopped) return 0;
                if (rScore <= alpha) return rScore;
            }
            // Reverse futility: static eval is far above beta at shallow/medium depth -> assume fail-high.
            if (depth <= 6 && pruneEval - g_rfpMult * depth + (improving ? g_rfpImp : 0) - (ttPv ? g_rfpTtPv : 0) >= beta) return pruneEval;
            // Null move: give the opponent a free move; if we still beat beta, prune (with Zugzwang verification).
            if (canNull && !hasExcl && !deepQueenCap && ply >= minNmpPly && depth >= 3 && pruneEval >= beta && b.hasNonPawnMaterial(b.stm)) {
                int R = g_nmpBase + depth / 4 + std::min(3, (pruneEval - beta) / g_nmpDiv);
                Board c = b;
                c.makeNull();
                tt->prefetch(c.key);
                keys.push_back(c.key);
                setChild(ply, Move(), true);
                mvPiece[ply] = NO_PIECE; mvTo[ply] = 0;
                int score = -negamax(c, depth - 1 - R, -beta, -beta + 1, ply + 1, false, nullptr, !cutNode, Move(), 0);
                keys.pop_back();
                if (stopped) return 0;
                if (score >= beta) {
                    const int nmpScore = score >= MATE - MAX_PLY ? beta : score;
                    const int nonPawns = popcount(b.occ[b.stm] & ~b.pc[b.stm][PAWN] & ~b.pc[b.stm][KING]);
                    if (minNmpPly > 0 || (depth < 12 && (depth < 8 || nonPawns >= 2))) return nmpScore;
                    // Verification search on the real board to guard against endgame Zugzwang.
                    minNmpPly = ply + 3 * std::max(0, depth - 1 - R) / 4;
                    const int v = negamax(b, std::max(1, depth - 1 - R), beta - 1, beta, ply, false, prev, false, Move(), 0);
                    minNmpPly = 0;
                    if (stopped) return 0;
                    if (v >= beta) return nmpScore;
                }
            }
        }

        Board::PinCheckInfo ci = b.computePinInfo(!check);

        // ProbCut: a capture that still beats beta + margin in a reduced search will very likely beat beta at full depth.
        if ((g_feat & 262144) && !hasExcl && !check && !isPv && noMate && depth >= 5 &&
            !(ttHit && ttDepth >= depth - 3 && ttScore < beta + g_probCutMargin)) {
            const int probBeta = beta + g_probCutMargin;
            const int seeNeed = std::max(0, probBeta - staticEval);
            MoveList pml;
            b.genPseudo(pml, true);
            int psc[256];
            for (int i = 0; i < pml.n; i++) psc[i] = scoreMove(b, pml.m[i], ply, hasTT ? &ttMove : nullptr);
            for (int i = 0; i < pml.n; i++) {
                pickBest(pml, psc, i);
                const Move pm = pml.m[i];
                if (psc[i] < 900000) break;
                if (isQuiet(pm)) continue;
                if (!b.isLegal(pm, ci)) continue;
                if (!see_ge(b, pm, seeNeed)) continue;
                Board pc = b;
                pc.make(pm);
                keys.push_back(pc.key);
                tt->prefetch(pc.key);
                setChild(ply, pm, false);
                mvPiece[ply] = b.mb[pm.from]; mvTo[ply] = pm.to;
                int ps = -qsearch(pc, -probBeta, -probBeta + 1, ply + 1);
                if (!stopped && ps >= probBeta)
                    ps = -negamax(pc, depth - 4, -probBeta, -probBeta + 1, ply + 1, true, &pm, !cutNode);
                keys.pop_back();
                if (stopped) return 0;
                if (ps >= probBeta) {
                    tt->store(b.key, pm, toTT(ps, ply), depth - 3, TT_LOWER, ttPv, rawEv);
                    return ps - (probBeta - beta);
                }
            }
        }

        // Continuation-history tables of the moves 1, 2, and 4 plies back (color-indexed).
        int16_t (*c1)[64] = nullptr;
        int16_t (*c2)[64] = nullptr;
        int16_t (*c4)[64] = nullptr;
        if (g_feat & 32) {
            const int opp = b.stm ^ 1;
            if (ply >= 1 && mvPiece[ply - 1] != NO_PIECE) c1 = contHist[opp * 6 + mvPiece[ply - 1]][mvTo[ply - 1]];
            if (ply >= 2 && mvPiece[ply - 2] != NO_PIECE) c2 = contHist[b.stm * 6 + mvPiece[ply - 2]][mvTo[ply - 2]];
            if (ply >= 4 && mvPiece[ply - 4] != NO_PIECE) c4 = contHist[b.stm * 6 + mvPiece[ply - 4]][mvTo[ply - 4]];
        }

        Move cmv;
        bool hasCm = false;
        if ((g_feat & 4) && prev) { cmv = counter[b.stm][prev->from][prev->to]; hasCm = cmv.from != cmv.to; }

        // Staged move generation (ply > 0): TT move -> good captures/promotions -> quiets -> bad captures.
        // Skips generating and scoring all quiet moves whenever the hash move or a winning capture cuts off!
        // Root (ply == 0) keeps the full ordered list because pvMove and prevRootNodes order all moves.
        const bool ttPseudo = hasTT && isPseudoLegal(b, ttMove);
        const bool staged = ttPseudo && ply > 0 && !(hasExcl && sameMove(ttMove, excluded));

        U64 enemyPawnAtt = 0;
        bool pawnAttReady = false;
        auto getEnemyPawnAtt = [&]() -> U64 {
            if (!pawnAttReady) {
                enemyPawnAtt = pawnAttacksBB(b.stm ^ 1, b.pc[b.stm ^ 1][PAWN]);
                pawnAttReady = true;
            }
            return enemyPawnAtt;
        };
        MoveList ml;
        int sc[256];
        int pickIdx = 0;
        Move badCaps[64];
        int nBadCaps = 0, badIdx = 0;
        enum { ST_ROOT_GEN, ST_ROOT, ST_TT, ST_GEN_CAPS, ST_CAPS, ST_GEN_QUIETS, ST_QUIETS, ST_BAD_CAPS, ST_DONE };
        int stage = (ply == 0) ? ST_ROOT_GEN : (staged ? ST_TT : ST_GEN_CAPS);
        auto nextMove = [&](Move& out) -> bool {
            for (;;) {
                switch (stage) {
                    case ST_ROOT_GEN: {
                        const U64 epa = getEnemyPawnAtt();
                        b.genPseudo(ml);
                        const Move* orderTT = ttPseudo ? &ttMove : nullptr;
                        for (int k = 0; k < ml.n; k++)
                            sc[k] = scoreMove(b, ml.m[k], ply, orderTT, hasCm ? &cmv : nullptr, c1, c2, c4, epa);
                        pickIdx = 0;
                        stage = ST_ROOT;
                        break;
                    }
                    case ST_ROOT: {
                        while (pickIdx < ml.n) {
                            pickBest(ml, sc, pickIdx);
                            const Move m = ml.m[pickIdx];
                            if ((m.flags & (F_CAPTURE | F_EP)) && sc[pickIdx] >= 950000 && sc[pickIdx] < 1500000 && !m.promo) {
                                const int vic = (m.flags & F_EP) ? PAWN : b.mb[m.to];
                                const int mov = b.mb[m.from];
                                if (SEE_VAL[vic] < SEE_VAL[mov] && !see_ge(b, m, 0)) {
                                    sc[pickIdx] -= 2000000;
                                    continue;
                                }
                            }
                            pickIdx++;
                            out = m;
                            return true;
                        }
                        stage = ST_DONE;
                        return false;
                    }
                    case ST_TT:
                        stage = ST_GEN_CAPS;
                        out = ttMove;
                        return true;
                    case ST_GEN_CAPS: {
                        ml.n = 0;
                        pickIdx = 0;
                        b.genPseudo(ml, true);
                        if (staged && !isQuiet(ttMove)) {
                            for (int k = 0; k < ml.n; k++)
                                if (sameMove(ml.m[k], ttMove)) { std::swap(ml.m[0], ml.m[k]); pickIdx = 1; break; }
                        }
                        for (int k = pickIdx; k < ml.n; k++)
                            sc[k] = scoreMove(b, ml.m[k], ply);
                        stage = ST_CAPS;
                        break;
                    }
                    case ST_CAPS: {
                        while (pickIdx < ml.n) {
                            pickBest(ml, sc, pickIdx);
                            const Move m = ml.m[pickIdx];
                            const int s = sc[pickIdx++];
                            if ((m.flags & (F_CAPTURE | F_EP)) && s >= 950000 && s < 1500000 && !m.promo) {
                                const int vic = (m.flags & F_EP) ? PAWN : b.mb[m.to];
                                const int mov = b.mb[m.from];
                                if (SEE_VAL[vic] < SEE_VAL[mov] && !see_ge(b, m, 0)) {
                                    if (nBadCaps < 64) badCaps[nBadCaps++] = m;
                                    continue;
                                }
                            }
                            out = m;
                            return true;
                        }
                        stage = ST_GEN_QUIETS;
                        break;
                    }
                    case ST_GEN_QUIETS: {
                        const U64 epa = getEnemyPawnAtt();
                        ml.n = 0;
                        pickIdx = 0;
                        b.genQuiets(ml);
                        if (staged && isQuiet(ttMove)) {
                            for (int k = 0; k < ml.n; k++)
                                if (sameMove(ml.m[k], ttMove)) { std::swap(ml.m[0], ml.m[k]); pickIdx = 1; break; }
                        }
                        for (int k = pickIdx; k < ml.n; k++)
                            sc[k] = scoreMove(b, ml.m[k], ply, nullptr, hasCm ? &cmv : nullptr, c1, c2, c4, epa);
                        stage = ST_QUIETS;
                        break;
                    }
                    case ST_QUIETS: {
                        if (pickIdx < ml.n) {
                            pickBest(ml, sc, pickIdx);
                            out = ml.m[pickIdx++];
                            return true;
                        }
                        stage = ST_BAD_CAPS;
                        break;
                    }
                    case ST_BAD_CAPS: {
                        if (badIdx < nBadCaps) {
                            out = badCaps[badIdx++];
                            return true;
                        }
                        stage = ST_DONE;
                        return false;
                    }
                    default:
                        return false;
                }
            }
        };

        const bool singularOK = !hasExcl && (g_feat & 256) && ply > 0 && ply < 2 * rootDepth && staged && depth >= 6 &&
                                ttDepth >= depth - 3 && ttFlag != TT_UPPER && std::abs(ttScore) < MATE - MAX_PLY;

        int best = -INF, bestRaw = -INF, legal = 0, nq = 0, nc = 0;
        bool bestFromRep = false;
        const bool useRootBias = (ply == 0 && !isHelper);
        Move bestMove, quiets[64], capsTried[32];
        Move m;
        while (nextMove(m)) {
            if (ply == 0 && rootMovesRestricted &&
                std::none_of(rootMoves.begin(), rootMoves.end(), [&](const Move& allowed) {
                    return sameMove(m, allowed);
                }))
                continue;
            if (hasExcl && sameMove(m, excluded)) continue;
            if (!b.isLegal(m, ci)) continue;  // strict pin/check legality BEFORE copying Board
            legal++;
            const bool quiet = isQuiet(m);
            const bool capture = m.flags & (F_CAPTURE | F_EP);
            bool givesCheck = false;
#ifdef MOVEGEN_CHECK
            b.fillCheckInfo(ci);
            givesCheck = b.givesCheck(m, ci);
#else
            if (legal > 1) {
                b.fillCheckInfo(ci);
                givesCheck = b.givesCheck(m, ci);
            }
#endif
            const int mover = b.mb[m.from];
            const int toRank = (b.stm == WHITE) ? (m.to >> 3) : (7 - (m.to >> 3));
            const bool passedPush = (mover == PAWN && toRank >= 5 && !(passedMask[b.stm][m.to] & b.pc[b.stm ^ 1][PAWN]));
            int hs = 0;  // history score of a quiet move
            if (quiet) {
                hs = hist[b.stm][m.from][m.to];
                if (c1) hs += c1[mover][m.to];
                if (c2) hs += c2[mover][m.to];
                if (c4) hs += c4[mover][m.to] / 2;
            }

            // Shallow/medium-depth pruning using lmrDepth (verified +31.9 Elo @ 10+0.1s).
            if (!isPv && !check && legal > 1 && best > -(MATE - MAX_PLY)) {
                if (quiet && !givesCheck && !passedPush) {
                    const int lmrR = (depth >= 3 && legal > 2) ? ((lmrTable[std::min(depth, 63)][std::min(legal, 63)] + 512) >> 10) : 0;
                    const int lmrDepth = std::max(1, depth - lmrR);
                    if (depth <= 5 && legal >= ((g_feat & 1) ? (improving ? g_lmpBaseImp : g_lmpBaseNoImp) : 4) + depth * depth) continue;  // late move pruning
                    if (lmrDepth <= 5 && pruneEval + g_fpBase + (improving ? g_fpImp : g_fpNoImp) * lmrDepth + hs / g_fpHistDiv <= alpha) continue;   // lmrDepth & history-aware futility
                    if ((g_feat & 128) && lmrDepth <= 4 && hs < -g_histPruneMult * lmrDepth) continue;     // lmrDepth-aware history pruning
                    if (lmrDepth <= 4 && !see_ge(b, m, -g_quietSeeMult * lmrDepth * lmrDepth)) continue;  // lmrDepth-aware quiet SEE pruning
                } else if (!quiet && !givesCheck && !m.promo && depth <= 5) {
                    const int victim = (m.flags & F_EP) ? PAWN : b.mb[m.to];
                    const int ch = (g_feat & 64) ? (int)capHist[b.stm][mover][m.to][victim] : 0;
                    if (!see_ge(b, m, -g_capSeeMult * depth - ch / g_capSeeHistDiv)) continue;  // capHist-aware capture SEE pruning
                }
            }

            // Singular extension: if every other move is clearly worse than the hash move, search it deeper.
            int ext = 0;
            if (singularOK && sameMove(m, ttMove)) {
                const int sBeta = ttScore - (g_seMargin * depth) / 100;
                const int s = negamax(b, (depth - 1) / 2, sBeta - 1, sBeta, ply, false, prev, cutNode, m, (int8_t)check);
                if (stopped) return 0;
                if (s < sBeta) {
                    ext = (!isPv && s < sBeta - g_seDblMargin && dblExt[ply] < 6) ? 2 : 1;
                    if (ext == 2) dblExt[ply]++;
                } else if (sBeta >= beta) return sBeta;  // multi-cut: even without the hash move we beat beta
                else if (ttScore >= beta) ext = -1;
                else if (cutNode) ext = -1;
            }

            Board c = b;
            c.make(m);
#ifdef MOVEGEN_CHECK
            if (c.inCheck(b.stm) || c.inCheck(c.stm) != givesCheck) {
                std::cerr << "MOVEGEN/CHECK MISMATCH on move " << moveStr(m) << "\n";
                std::abort();
            }
#endif
            keys.push_back(c.key);
            tt->prefetch(c.key);
            setChild(ply, m, false);
            mvPiece[ply] = mover; mvTo[ply] = m.to;
            const U64 nodesBefore = nodes;
            const int mBias = useRootBias ? (int)rootScar[m.from][m.to][m.promo] : 0;
            const int effAlpha = (mBias == 0 || alpha <= -(MATE - MAX_PLY)) ? alpha : (alpha - mBias);
            const int effBeta  = (mBias == 0 || beta  >=  (MATE - MAX_PLY)) ? beta  : (beta  - mBias);
            int rawScore;
            const int newDepth = depth - 1 + ext;
            const int8_t childCheck = (legal > 1) ? (int8_t)givesCheck : -1;
            if (legal == 1) {
                rawScore = -negamax(c, newDepth, -effBeta, -effAlpha, ply + 1, true, &m, isPv ? false : !cutNode, Move(), childCheck);
            } else {
                // High-resolution (1024-scaled) LMR for quiet and late losing captures, then PVS zero-window search.
                int r = 0;
                if (depth >= 3 && legal > (isPv ? 3 : 2) && !check && !givesCheck) {
                    if (quiet) {
                        int r1024 = lmrTable[std::min(depth, 63)][std::min(legal, 63)];
                        if (ttPv) r1024 -= g_lmrTtPv;
                        if ((g_feat & 1) && !improving) r1024 += g_lmrNoImp;
                        if (g_feat & 2) r1024 -= std::max(-2048, std::min(2048, hs / g_lmrHistDiv));
                        if ((g_feat & 512) && cutNode) r1024 += g_lmrCutNode;
                        if (sameMove(m, killers[ply][0]) || sameMove(m, killers[ply][1]) || (hasCm && sameMove(m, cmv))) r1024 -= g_lmrKiller;
                        if (passedPush) r1024 -= 1024;
                        if (mover != PAWN && mover != KING && (enemyPawnAtt & bit(m.from)) && !(enemyPawnAtt & bit(m.to))) r1024 -= 1024;
                        if (mover != PAWN && mover != KING && (kingAtt[lsb(b.pc[b.stm ^ 1][KING])] & bit(m.to)) && !(enemyPawnAtt & bit(m.to))) r1024 -= 512;
                        if (g_rapidAttack > 0 && b.pc[b.stm][QUEEN] && !(enemyPawnAtt & bit(m.to))) {
                            const int ek = lsb(b.pc[b.stm ^ 1][KING]);
                            const U64 kzFiles = fileMask[ek & 7] | adjFileMask[ek & 7];
                            if (mover == PAWN) {
                                const int rRank = (b.stm == WHITE) ? (m.to >> 3) : (7 - (m.to >> 3));
                                if (rRank >= 3 && (kzFiles & bit(m.to))) r1024 -= (512 * g_rapidAttack) / 100;
                            } else if (mover != KING && ((shieldMask[b.stm ^ 1][ek] | kingAtt[ek]) & bit(m.to))) {
                                r1024 -= (384 * g_rapidAttack) / 100;
                            }
                        }
                        if (deepQueenCap) r1024 -= 512;
                        // Asymmetric passed-pawn contest guard: catch Rook/Queen/blockader replies to rank 6/7 passed-pawn pushes (e.g. 60...Ra5 vs 60.a6).
                        if (mover != PAWN && mover != KING && prev && b.mb[prev->to] == PAWN) {
                            const int opp = b.stm ^ 1;
                            const int pRank = (opp == WHITE) ? (prev->to >> 3) : (7 - (prev->to >> 3));
                            if (pRank >= 5 && !(passedMask[opp][prev->to] & b.pc[b.stm][PAWN])) {
                                const int front = (opp == WHITE) ? ((int)prev->to + 8) : ((int)prev->to - 8);
                                if (m.to == front || ((mover == ROOK || mover == QUEEN) &&
                                    ((m.to & 7) == (prev->to & 7) || (m.to >> 3) == (prev->to >> 3)))) {
                                    r1024 -= 1024;
                                }
                            }
                        }
                        if (hasTT && (ttMove.flags & (F_CAPTURE | F_EP))) r1024 += g_lmrTtCap;
                        r = std::max(0, std::min((r1024 + 512) >> 10, newDepth - 1));
                    } else if (!isPv && !m.promo && depth >= 4 && legal > 4) {
                        const int victim = (m.flags & F_EP) ? PAWN : b.mb[m.to];
                        const int ch = (g_feat & 64) ? (int)capHist[b.stm][mover][m.to][victim] : 0;
                        if (ch < 2048 && !see_ge(b, m, 1))
                            r = std::max(0, std::min(1 + (!improving ? 1 : 0) - ch / 4096, newDepth - 1));
                    }
                }
                rawScore = -negamax(c, newDepth - r, -effAlpha - 1, -effAlpha, ply + 1, true, &m, !cutNode, Move(), childCheck);
                if (rawScore > effAlpha && r > 0)
                    rawScore = -negamax(c, newDepth, -effAlpha - 1, -effAlpha, ply + 1, true, &m, !cutNode, Move(), childCheck);
                if (rawScore > effAlpha && rawScore < effBeta)
                    rawScore = -negamax(c, newDepth, -effBeta, -effAlpha, ply + 1, true, &m, false, Move(), childCheck);
            }
            const bool directRep = (!stopped && rawScore == drawScore(b)) && isRepetition(c);
            int score = rawScore;
            if (mBias != 0 && rawScore != 0 && std::abs(rawScore) < MATE - MAX_PLY) {
                score = rawScore + mBias;
            }
            keys.pop_back();
            if (stopped) return 0;
            if (ply == 0) {
                rootNodes[m.from][m.to] += nodes - nodesBefore;
                rootMoveScores.push_back({m, score});
            }
            if (score > best) {
                best = score; bestRaw = rawScore; bestMove = m; bestFromRep = directRep;
                if (ply == 0) { iterBest = m; rootBest = score; }
            }
            if (score > alpha) {
                alpha = score;
                if (isPv) {  // copy the child's line below this move
                    pv[ply][ply] = m;
                    for (int j = ply + 1; j < pvLen[ply + 1]; j++) pv[ply][j] = pv[ply + 1][j];
                    pvLen[ply] = std::max(ply + 1, pvLen[ply + 1]);
                }
                if (alpha >= beta) {
                    const int bonus = std::min(depth * depth * g_histMult, g_histMax);
                    if (quiet) {
                        if (!sameMove(killers[ply][0], m)) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                        if ((g_feat & 4) && prev) counter[b.stm][prev->from][prev->to] = m;
                        updateHist(hist[b.stm][m.from][m.to], bonus);
                        for (int q = 0; q < nq; q++) updateHist(hist[b.stm][quiets[q].from][quiets[q].to], -bonus);
                        if (c1) {
                            updateHist(c1[mover][m.to], bonus);
                            for (int q = 0; q < nq; q++) updateHist(c1[b.mb[quiets[q].from]][quiets[q].to], -bonus);
                        }
                        if (c2) {
                            updateHist(c2[mover][m.to], bonus);
                            for (int q = 0; q < nq; q++) updateHist(c2[b.mb[quiets[q].from]][quiets[q].to], -bonus);
                        }
                        if (c4) {
                            const int b4 = bonus / 2;
                            updateHist(c4[mover][m.to], b4);
                            for (int q = 0; q < nq; q++) updateHist(c4[b.mb[quiets[q].from]][quiets[q].to], -b4);
                        }
                    }
                    if (g_feat & 64) {
                        if (capture) updateHist(capHist[b.stm][mover][m.to][(m.flags & F_EP) ? PAWN : b.mb[m.to]], bonus);
                        for (int q = 0; q < nc; q++)
                            updateHist(capHist[b.stm][b.mb[capsTried[q].from]][capsTried[q].to][(capsTried[q].flags & F_EP) ? PAWN : b.mb[capsTried[q].to]], -bonus);
                    }
                    break;
                }
            }
            if (quiet && nq < 64) quiets[nq++] = m;
            else if (capture && nc < 32) capsTried[nc++] = m;
        }
        if (legal == 0) return hasExcl ? alpha : (check ? -MATE + ply : drawScore(b));  // checkmate / stalemate
        if (!hasExcl) {
            int flag = best <= alphaOrig ? TT_UPPER : best >= beta ? TT_LOWER : TT_EXACT;
            if (!bestFromRep && b.half < 90) {
                const int ttStoreScore = (ply == 0 && bestRaw > -INF) ? bestRaw : best;
                if ((g_feat & 65536) && !check && std::abs(ttStoreScore) < MATE - MAX_PLY &&
                    (bestMove.from == bestMove.to || isQuiet(bestMove)) &&
                    !(flag == TT_LOWER && ttStoreScore <= staticEval) && !(flag == TT_UPPER && ttStoreScore >= staticEval)) {
                    const int resid = std::max(-64, std::min(64, ttStoreScore - staticEval));
                    const int delta = resid * std::min(depth, 12) / 4;
                    auto updCorr = [&](int16_t& e) {
                        int next = (int)e + delta - (int)e * std::abs(delta) / 2048;
                        e = (int16_t)std::max(-2048, std::min(2048, next));
                    };
                    updCorr(corrHist[b.stm][pawnIdx(b)]);
                    updCorr(minorCorr[b.stm][minorIdx(b)]);
                    updCorr(nonPawnCorr[b.stm][WHITE][nonPawnIdx(b, WHITE)]);
                    updCorr(nonPawnCorr[b.stm][BLACK][nonPawnIdx(b, BLACK)]);
                    if (ply >= 1 && mvPiece[ply - 1] != NO_PIECE)
                        updCorr(prevCorr[b.stm][mvPiece[ply - 1]][mvTo[ply - 1]]);
                    if (ply >= 2 && mvPiece[ply - 2] != NO_PIECE)
                        updCorr(prev2Corr[b.stm][mvPiece[ply - 2]][mvTo[ply - 2]]);
                }
                tt->store(b.key, flag == TT_UPPER ? Move() : bestMove, toTT(ttStoreScore, ply), depth, flag, ttPv, rawEv);
            }
        }
        return best;
    }

    std::string pvString(const Move& first) const {
        std::string s = moveStr(first);
        for (int i = 1; i < pvLen[0]; i++) s += " " + moveStr(pv[0][i]);
        return s;
    }

    // Iterative deepening with aspiration windows. Returns best move; (0,0) move if there are no legal moves.
    Move think(const Board& root, int maxDepth, double softMs, double hardMsIn, bool incrementalClock = false) {
        rootColor = root.stm;
        rootKeyIdx = std::max(0, (int)keys.size() - 1);
        minNmpPly = 0;
        std::memset(prevRootNodes, 0, sizeof prevRootNodes);
        nodes = 0; stopped = false; hasPv = false; hardMs = hardMsIn; lastScore = 0;
        completedDepth = 0; completedScore = -INF; completedMove = Move();
        rootVerified = false;
        rootMoveScores.clear();
        completedRootScores.clear();
        if (!isHelper) lastInfoLine.clear();
        if (g_feat & 16) {  // keep what was learned earlier in the game, but age it
            for (int16_t* p = &hist[0][0][0]; p != &hist[0][0][0] + 2 * 64 * 64; ++p) *p /= 2;
            for (int16_t* p = &contHist[0][0][0][0]; p != &contHist[0][0][0][0] + 12 * 64 * 6 * 64; ++p) *p /= 2;
            for (int16_t* p = &capHist[0][0][0][0]; p != &capHist[0][0][0][0] + 2 * 6 * 64 * 6; ++p) *p /= 2;
        } else {
            clearHeuristics();
        }
        for (int& e : evalStack) e = -INF;
        for (int& p : mvPiece) p = NO_PIECE;
        for (auto& k : killers) k[0] = k[1] = Move();
        if (!isHelper) tt->newSearch();
        t0 = std::chrono::steady_clock::now();
        ast[0].valid = false;
        ast[0].bValid[0] = false; ast[0].bValid[1] = false;
        ast[0].b2Valid[0] = false; ast[0].b2Valid[1] = false;

        MoveList legalMoves;
        root.genLegal(legalMoves);
        if (rootMovesRestricted) {
            MoveList filtered;
            for (int i = 0; i < legalMoves.n; i++) {
                for (const Move& allowed : rootMoves) {
                    if (sameMove(legalMoves.m[i], allowed)) {
                        filtered.m[filtered.n++] = legalMoves.m[i];
                        break;
                    }
                }
            }
            legalMoves = filtered;
        }
        if (legalMoves.n == 0) return Move();
        bool autoRestrictedDraw = false;
        syzygyRestricted = false;
        bool syzygyWinMateHunt = false;
        Move syzygyFallbackMove;
        if (!isHelper && !rootMovesRestricted && root.half < 100 && !isRepetition(root)) {
            Move tbMove;
            unsigned wdl = TB_DRAW;
            if (probeSyzygyRoot(root, tbMove, wdl)) {
                const char* outcome = wdl == TB_WIN ? "win" :
                    wdl == TB_CURSED_WIN ? "cursed win" :
                    wdl == TB_BLESSED_LOSS ? "blessed loss" :
                    wdl == TB_LOSS ? "loss" : "draw";
                emit(std::string("info string Syzygy root hit: ") + outcome);
                if (wdl == TB_WIN && root.half < 66) {
                    // Search among guaranteed TB_WIN moves for a direct forced checkmate (Mate in 1..8) so the engine
                    // never pushes random DTZ=1 pawns when a clean checkmate is on the board! Fallback to tbMove if none.
                    std::vector<Move> winMoves;
                    MoveList winList;
                    for (int i = 0; i < legalMoves.n; i++) {
                        Board c = root;
                        c.make(legalMoves.m[i]);
                        MoveList oppLm;
                        c.genLegal(oppLm);
                        if (oppLm.n == 0 && c.inCheck(c.stm)) {
                            const int mateSc = MATE - 1;
                            lastInfoLine = "info depth 1 " + formatScoreAndWdl(mateSc, popcount(root.all)) +
                                           " nodes 1 nps 1000 time 1 pv " + moveStr(legalMoves.m[i]);
                            if (verbose) emit(lastInfoLine);
                            return legalMoves.m[i];
                        }
                        if (insufficientMaterial(c) || isRepetition(c)) continue;
                        if (c.castling == 0 && syzygyInRange(c)) {
                            const unsigned cwdl = probeSyzygyWdl(c);
                            if (cwdl == TB_LOSS) {
                                winMoves.push_back(legalMoves.m[i]);
                                winList.m[winList.n++] = legalMoves.m[i];
                            }
                        }
                    }
                    if (winMoves.size() >= 2) {
                        rootMoves = winMoves;
                        rootMovesRestricted = true;
                        autoRestrictedDraw = true;
                        syzygyRestricted = true;
                        syzygyWinMateHunt = true;
                        syzygyFallbackMove = tbMove;
                        legalMoves = winList;
                        softMs = std::min(softMs, 250.0);
                        hardMs = std::min(hardMs, 400.0);
                        maxDepth = std::min(maxDepth, 16);
                    } else {
                        const int tbSc = 20000;
                        lastInfoLine = "info depth 1 " + formatScoreAndWdl(tbSc, popcount(root.all)) +
                                       " nodes 1 nps 1000 time 1 pv " + moveStr(tbMove);
                        if (verbose) emit(lastInfoLine);
                        return tbMove;
                    }
                } else if (wdl != TB_DRAW || root.half >= 80) {
                    const int tbSc = wdl == TB_WIN ? 20000 :
                                     wdl == TB_LOSS ? -20000 : 0;
                    lastInfoLine = "info depth 1 " + formatScoreAndWdl(tbSc, popcount(root.all)) +
                                   " nodes 1 nps 1000 time 1 pv " + moveStr(tbMove);
                    if (verbose) emit(lastInfoLine);
                    return tbMove;
                } else {
                    // In a tablebase draw, filter root moves to guaranteed non-losing tablebase moves and search normally
                    // so the engine keeps material/pressure instead of throwing pieces away into an instant 0.00 draw.
                    std::vector<Move> safeDraws;
                    MoveList safeList;
                    for (int i = 0; i < legalMoves.n; i++) {
                        Board c = root;
                        c.make(legalMoves.m[i]);
                        if (insufficientMaterial(c)) {
                            // Only accept instant insufficient-material liquidation if no other safe move exists
                            continue;
                        }
                        if (c.castling == 0 && syzygyInRange(c)) {
                            const unsigned cwdl = probeSyzygyWdl(c);
                            if (cwdl != TB_RESULT_FAILED && cwdl <= TB_DRAW) {
                                safeDraws.push_back(legalMoves.m[i]);
                                safeList.m[safeList.n++] = legalMoves.m[i];
                            }
                        }
                    }
                    if (safeDraws.empty()) return tbMove;
                    rootMoves = safeDraws;
                    rootMovesRestricted = true;
                    autoRestrictedDraw = true;
                    syzygyRestricted = true;
                    legalMoves = safeList;
                }
            }
        }
        struct RestoreRestrict {
            Search* s; bool active;
            ~RestoreRestrict() { if (active) { s->rootMovesRestricted = false; s->rootMoves.clear(); } }
        } restoreRestrict{this, autoRestrictedDraw};
        Move best = legalMoves.m[0];  // fallback if we run out of time at depth 1
        iterBest = best;
        if (!isHelper && !rootVerification && legalMoves.n == 1 && softMs < 1e17) {
            Board after = root;
            after.make(best);
            const int onlySc = insufficientMaterial(after) ? 0 : -eval(after, 1);
            lastInfoLine = "info depth 1 " + formatScoreAndWdl(onlySc, popcount(after.all)) +
                           " nodes 1 nps 1000 time 1 pv " + moveStr(best);
            if (verbose) emit(lastInfoLine);
            return best;  // forced move: don't burn clock
        }

        // Precompute root scar penalties for previously identified traps.
        std::memset(rootScar, 0, sizeof rootScar);
        if (!isHelper) {
            for (const ScarEntry& se : g_scars) {
                if (se.key == root.key && se.promo < 6)
                    rootScar[se.from][se.to][se.promo] = (int16_t)(-se.penalty);
            }
            ast[0].bd = &root;
            ast[0].valid = false;
            ast[0].bValid[0] = false; ast[0].bValid[1] = false;
            ast[0].b2Valid[0] = false; ast[0].b2Valid[1] = false;
            lastScore = root.inCheck(root.stm) ? 0 : eval(root, 0);
            ast[0].valid = false;
            ast[0].bValid[0] = false; ast[0].bValid[1] = false;
            ast[0].b2Valid[0] = false; ast[0].b2Valid[1] = false;
        }

        // Helper threads skip some depths so that they spread over different parts of the tree.
        static const int skipSize[20] = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
        static const int skipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

        double prevMs = 0;
        int prevScore = 0, stability = 0;
        Move prevBest = best, lastEmittedBest;
        for (int d = 1; d <= maxDepth; d++) {
            if (isHelper) {
                const int k = (helperId - 1) % 20;
                if (d > 1 && ((d + skipPhase[k]) / skipSize[k]) % 2) continue;
            }
            rootDepth = d;
            std::memset(rootNodes, 0, sizeof rootNodes);
            const U64 nodes0 = nodes;
            int alpha = -INF, beta = INF, delta = g_aspDelta, score;
            int searchDepth = d;
            if (d >= 5) { alpha = std::max(-INF, prevScore - delta); beta = std::min(INF, prevScore + delta); }
            while (true) {
                rootBest = -INF;
                rootMoveScores.clear();
                score = negamax(root, searchDepth, alpha, beta, 0);
                if (stopped) break;
                if (score <= alpha) {
                    if (std::abs(beta) < 2000) beta = (alpha + beta) / 2;
                    alpha = (delta >= 350) ? -INF : std::max(-INF, score - delta);
                    searchDepth = d;
                } else if (score >= beta) {
                    best = pvMove = iterBest;
                    hasPv = true;
                    beta = (delta >= 220 || score >= 1200) ? INF : std::min(INF, score + delta);
                    if (searchDepth > 1 && d - searchDepth < 3 && std::abs(score) < MATE - MAX_PLY) searchDepth--;
                } else break;
                delta += delta / 2 + 12;
            }
            if (stopped) {
                // A partial iteration is only trustworthy if some root move already beat the window's alpha.
                if (rootBest > alpha) best = iterBest;
                if (verbose && lastEmittedBest.from != lastEmittedBest.to && !sameMove(best, lastEmittedBest)) {
                    double ms = elapsedMs();
                    const U64 totalNodes = nodes + g_helperNodes.load(std::memory_order_relaxed);
                    const int scOut = rootBest > alpha ? rootBest : prevScore;
                    std::ostringstream os;
                    os << "info depth " << d << " " << formatScoreAndWdl(scOut, popcount(root.all))
                       << " nodes " << totalNodes << " nps " << (U64)(totalNodes * 1000.0 / std::max(ms, 1.0))
                       << " time " << (long long)ms << " pv " << moveStr(best);
                    lastInfoLine = os.str();
                    emit(lastInfoLine);
                    lastEmittedBest = best;
                }
                break;
            }
            best = pvMove = iterBest;
            hasPv = true;
            std::memcpy(prevRootNodes, rootNodes, sizeof rootNodes);
            completedDepth = d; completedMove = best; completedScore = score;
            completedRootScores = rootMoveScores;
            const int scoreDrop = d >= 2 ? (prevScore - score) : 0;
            const int scoreSwing = d >= 2 ? std::abs(score - prevScore) : 0;
            prevScore = score;
            lastScore = score;
            stability = sameMove(best, prevBest) ? stability + 1 : 0;
            prevBest = best;

            double ms = elapsedMs();
            if (verbose) {
                std::ostringstream os;
                const U64 totalNodes = nodes + g_helperNodes.load(std::memory_order_relaxed);
                os << "info depth " << d << " " << formatScoreAndWdl(score, popcount(root.all))
                   << " nodes " << totalNodes << " nps " << (U64)(totalNodes * 1000.0 / std::max(ms, 1.0))
                   << " time " << (long long)ms << " pv " << pvString(best);
                lastInfoLine = os.str();
                emit(lastInfoLine);
                lastEmittedBest = best;
            }

            if (std::abs(score) >= MATE - MAX_PLY) break;  // forced mate found
            if (isHelper) continue;                         // helpers run until the main thread stops them
            double iterMs = ms - prevMs;
            prevMs = ms;
            if (g_pondering.load(std::memory_order_relaxed)) continue;
            double soft = softMs;
            if ((g_feat & 1024) && softMs < 1e17 && d >= 6) {
                // Spend less when the best move is stable and dominates the root, more under uncertainty
                // (best move flips, falling evaluation, or large score swings).
                static const double stab[5] = {1.45, 1.22, 1.02, 0.92, 0.84};
                const U64 tot = nodes - nodes0;
                const double frac = tot ? (double)rootNodes[best.from][best.to] / (double)tot : 0.5;
                double scale = std::max(0.68, stab[std::min(stability, 4)] * std::max(0.68, std::min(1.55, 1.55 - frac)));
                if (scoreDrop > 15) scale *= 1.0 + std::min(scoreDrop, 80) / 90.0;
                else if (scoreSwing > 30) scale *= 1.0 + std::min(scoreSwing - 20, 50) / 150.0;
                const bool queensOnBoard = (root.pc[WHITE][QUEEN] | root.pc[BLACK][QUEEN]) != 0;
                if (!queensOnBoard && stability >= 4 && frac > 0.88 && scoreSwing <= 8) scale *= 0.88;
                // Don't burn clock when already clearly winning (+4.00+) with a stable move.
                if (!queensOnBoard && lastScore >= 400 &&
                    stability >= 3 && frac > 0.80 && scoreDrop <= 0) scale *= 0.75;
                // Commitment / Cliff Guard: if the engine just switched to an irreversible pawn move or sacrifice
                // on this iteration (stability == 0), invest extra soft time to verify 1 deeper ply against refutations.
                if (stability == 0 && d >= 7 &&
                    (root.mb[best.from] == PAWN || ((best.flags & F_CAPTURE) && !see_ge(root, best, 0)))) {
                    scale *= 1.20;
                }
                soft = softMs * scale;
                if (hardMs < 20000.0 && !incrementalClock)
                    soft = std::min(soft, hardMs * 0.55);
            }
            if (incrementalClock && softMs < 1e17)
                soft = std::min(soft, hardMs * 0.55);
            if (wasPonder && soft < 1e17) {
                const double realMs = clockElapsedMs();
                const double ponderMs = std::max(0.0, ms - realMs);
                const double effSoft = std::max(soft * 0.30, soft - 0.65 * ponderMs);
                if (realMs >= effSoft || realMs + 2.0 * iterMs > std::min(hardMs, effSoft * 2.5 + 50.0)) break;
                continue;
            }
            // Next depth usually costs ~2x+ the last one: skip it if it would exceed hard limit.
            if (!rootVerification &&
                (ms >= soft || ms + 2.0 * iterMs > std::min(hardMs, soft * 2.5))) break;
        }
        if ((g_feat & FEAT_ROOT_VERIFY) && !rootVerification && !isHelper &&
            !rootMovesRestricted && !stopped && !g_pondering.load(std::memory_order_relaxed) &&
            completedDepth >= 5 && completedScore >= 175 &&
            completedScore < MATE - MAX_PLY && completedMove.from != completedMove.to) {
            std::vector<RootMoveScore> ordered = completedRootScores;
            std::stable_sort(ordered.begin(), ordered.end(), [](const RootMoveScore& a, const RootMoveScore& b) {
                return a.score > b.score;
            });
            Move challenger;
            for (const RootMoveScore& candidate : ordered) {
                if (sameMove(candidate.move, completedMove)) continue;
                if (candidate.score < completedScore - 300) break;
                challenger = candidate.move;
                break;
            }

            if (challenger.from != challenger.to) {
                const int verifyDepth = std::min(maxDepth, completedDepth + 1);
                double budgetMs = 1e18;
                if (hardMs < 1e17) {
                    const double rem = hardMs - clockElapsedMs();
                    budgetMs = (rem > 120.0) ? std::min(softMs * 0.35, rem * 0.65) : 0.0;
                }
                if (verifyDepth > 0 && budgetMs >= 2.0) {
                    auto verifier = std::make_unique<Search>();
                    verifier->tt = tt;
                    verifier->keys = keys;
                    verifier->rootVerification = true;
                    verifier->rootMovesRestricted = true;
                    verifier->rootMoves = {completedMove, challenger};
                    verifier->verbose = false;
                    verifier->nodeLimit = nodeLimit == ~0ULL ? ~0ULL :
                        (nodeLimit > nodes ? nodeLimit - nodes : 0);
                    if (verifier->nodeLimit > 0) {
                        verifier->think(root, verifyDepth, budgetMs, budgetMs);
                        nodes += verifier->nodes;
                        if (verifier->completedDepth >= verifyDepth &&
                            sameMove(verifier->completedMove, challenger)) {
                            best = completedMove = iterBest = pvMove = challenger;
                            completedScore = lastScore = rootBest = verifier->completedScore;
                            completedDepth = rootDepth = verifier->completedDepth;
                            pvLen[0] = (int)std::min((size_t)(MAX_PLY + 2), (size_t)verifier->pvLen[0]);
                            for (int i = 0; i < pvLen[0]; i++) pv[0][i] = verifier->pv[0][i];
                            rootVerified = true;

                            const double ms = elapsedMs();
                            const U64 totalNodes = nodes + g_helperNodes.load(std::memory_order_relaxed);
                            std::ostringstream os;
                            os << "info depth " << completedDepth << " "
                               << formatScoreAndWdl(completedScore, popcount(root.all))
                               << " nodes " << totalNodes << " nps "
                               << (U64)(totalNodes * 1000.0 / std::max(ms, 1.0))
                               << " time " << (long long)ms << " pv " << pvString(best);
                            lastInfoLine = os.str();
                            if (verbose) {
                                emit("info string root verification selected " + moveStr(challenger));
                                emit(lastInfoLine);
                            }
                        } else if (verbose && verifier->completedDepth >= verifyDepth) {
                            emit("info string root verification retained the primary move");
                        } else if (verbose) {
                            emit("info string root verification incomplete; keeping the primary search result");
                        }
                    } else if (verbose) {
                        emit("info string root verification skipped because the node limit was reached");
                    }
                } else if (verbose) {
                    emit("info string root verification skipped because the time budget was exhausted");
                }
            }
        }

        // If hunting for a direct checkmate in a TB_WIN position and no forced checkmate was found yet,
        // play Fathom's exact DTZ-optimal move so 50-move conversion is 100% guaranteed.
        if (syzygyWinMateHunt && completedScore < MATE - MAX_PLY) {
            completedMove = syzygyFallbackMove;
            completedDepth = 100;
            lastInfoLine = "info depth " + std::to_string(std::max(1, rootDepth)) + " " +
                           formatScoreAndWdl(20000, popcount(root.all)) + " pv " + moveStr(syzygyFallbackMove);
            if (verbose) emit(lastInfoLine);
            return syzygyFallbackMove;
        }
        return best;
    }
};
Search searcher;
std::vector<std::unique_ptr<Search>> g_helpers;
int g_threads = 1;
double g_moveOverhead = 10;

// ---------- UCI ----------
const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

bool applyMoveStr(Board& b, const std::string& s) {
    MoveList ml;
    b.genLegal(ml);
    for (int i = 0; i < ml.n; i++)
        if (moveStr(ml.m[i]) == s) { b.make(ml.m[i]); return true; }
    return false;
}

bool isGoParameter(const std::string& token) {
    return token == "depth" || token == "movetime" || token == "wtime" || token == "btime" ||
           token == "winc" || token == "binc" || token == "movestogo" || token == "nodes" ||
           token == "infinite" || token == "ponder" || token == "perft" || token == "searchmoves";
}

std::vector<Move> parseSearchMoves(const Board& board, const std::vector<std::string>& tokens) {
    MoveList legal;
    board.genLegal(legal);
    std::vector<Move> moves;
    for (const std::string& token : tokens) {
        for (int i = 0; i < legal.n; i++) {
            if (moveStr(legal.m[i]) == token) {
                if (std::none_of(moves.begin(), moves.end(), [&](const Move& move) {
                        return sameMove(move, legal.m[i]);
                    }))
                    moves.push_back(legal.m[i]);
                break;
            }
        }
    }
    return moves;
}

std::thread worker;
bool searchIsInfinite = false;
void stopSearch() {
    g_pondering.store(false, std::memory_order_release);
    g_stop.store(true, std::memory_order_release);
    if (worker.joinable()) worker.join();
    g_stop.store(false, std::memory_order_relaxed);
}

void uciLoop() {
    Board board;
    board.setFen(START_FEN);
    searcher.keys = {board.key};
    bool posBad = false;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd;
        is >> cmd;
        if (cmd == "uci") {
            emit("id name BitChess 1.0\nid author you\noption name Hash type spin default 32 min 1 max 32768\n"
                 "option name Threads type spin default 1 min 1 max 64\n"
                 "option name Ponder type check default false\n"
                 "option name UCI_ShowWDL type check default true\n"
                 "option name Move Overhead type spin default 10 min 0 max 5000\n"
                 "option name Clear Hash type button\n"
                 "option name SyzygyPath type string default <empty>\n"
                 "option name SyzygyProbeLimit type spin default 7 min 0 max 7\n"
                 "option name Contempt type spin default 0 min -100 max 100\n"
                 "option name Aggression type spin default 0 min 0 max 200\n"
                 "option name MoreComplex type spin default 0 min 0 max 100\n"
                 "option name RapidAttack type spin default 0 min 0 max 100\n"
                 "option name ScarFile type string default <empty>\n"
                 "option name HKPMatAnchor type spin default 100 min 0 max 200\n"
                 "option name EvalScale type spin default 187 min 0 max 800\n"
                 "option name RFP_Mult type spin default 181 min 30 max 220\n"
                 "option name RFP_Imp type spin default 146 min 0 max 150\n"
                 "option name FP_Base type spin default 60 min 10 max 240\n"
                 "option name FP_Imp type spin default 174 min 30 max 220\n"
                 "option name FP_NoImp type spin default 101 min 20 max 180\n"
                 "option name Razor_Mult type spin default 270 min 80 max 450\n"
                 "option name NMP_Div type spin default 309 min 60 max 400\n"
                 "option name ProbCut_Margin type spin default 159 min 60 max 400\n"
                 "option name LMR_Base type spin default 173 min 10 max 180\n"
                 "option name LMR_Div type spin default 247 min 100 max 400\n"
                 "option name Asp_Delta type spin default 6 min 5 max 60\n"
                 "option name Razor_Base type spin default 121 min 50 max 300\n"
                 "option name RFP_TtPv type spin default 47 min 0 max 100\n"
                 "option name NMP_Base type spin default 3 min 2 max 5\n"
                 "option name QS_Delta type spin default 379 min 80 max 450\n"
                 "option name LMP_BaseImp type spin default 10 min 2 max 12\n"
                 "option name LMP_BaseNoImp type spin default 5 min 1 max 8\n"
                 "option name FP_HistDiv type spin default 25 min 16 max 256\n"
                 "option name HistPrune_Mult type spin default 2622 min 600 max 3600\n"
                 "option name QuietSEE_Mult type spin default 54 min 10 max 80\n"
                 "option name CapSEE_Mult type spin default 159 min 20 max 160\n"
                 "option name CapSEE_HistDiv type spin default 56 min 8 max 128\n"
                 "option name SE_Margin type spin default 141 min 100 max 350\n"
                 "option name SE_DblMargin type spin default 50 min 5 max 80\n"
                 "option name LMR_HistDiv type spin default 5 min 2 max 12\n"
                 "option name LMR_CutNode type spin default 628 min 256 max 2048\n"
                 "option name LMR_TtPv type spin default 396 min 256 max 2048\n"
                 "option name LMR_NoImp type spin default 489 min 256 max 2048\n"
                 "option name LMR_Killer type spin default 269 min 256 max 2048\n"
                 "option name LMR_TtCap type spin default 838 min 256 max 2048\n"
                 "option name Hist_Mult type spin default 34 min 10 max 60\n"
                 "option name Hist_Max type spin default 1276 min 600 max 3000\n"
                 "option name Corr_Clamp type spin default 202 min 60 max 320\n"
                 "option name Corr_Div type spin default 56 min 12 max 64\n"
                 "option name CapHist_OrdDiv type spin default 56 min 8 max 128\n"
                 "option name EvalFile type string default models/nnue_v6_16hm_h1024_800sb.bin\n"
                 "option name EvalFile2 type string default <empty>\n"
                 "option name UseNNUE type check default true\n"
                 "option name UCI_Chess960 type check default false\n"
                 "option name Features type spin default " + std::to_string(g_feat) + " min 0 max " + std::to_string(FEAT_MAX) + "\n"
                 "info string " + g_nnueInfo + "\ninfo string " + g_nnueInfo2 + "\nuciok");
        } else if (cmd == "isready") {
            emit("readyok");
        } else if (cmd == "setoption") {
            stopSearch();
            std::string tok, name, value;
            is >> tok;  // "name"
            while (is >> tok && tok != "value") name += (name.empty() ? "" : " ") + tok;
            std::getline(is, value);  // rest of the line (EvalFile paths may contain spaces)
            value.erase(0, value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t\r\n") + 1);
            if (name == "Hash" && !value.empty()) searcher.ownTT.resize((size_t)std::max(1, std::min(32768, std::stoi(value))));
            else if (name == "UCI_Chess960" && !value.empty()) g_chess960 = (value == "true");
            else if (name == "Features" && !value.empty()) g_feat = std::max(0, std::min(FEAT_MAX, std::stoi(value)));
            else if (name == "Threads" && !value.empty()) {
                g_threads = std::max(1, std::min(64, std::stoi(value)));
                g_helpers.resize(g_threads - 1);
                for (auto& h : g_helpers) if (!h) h = std::make_unique<Search>();
            } else if (name == "Move Overhead" && !value.empty()) g_moveOverhead = std::max(0, std::min(5000, std::stoi(value)));
            else if (name == "SyzygyProbeLimit" && !value.empty())
                g_syzygyProbeLimit = std::max(0, std::min(7, std::stoi(value)));
            else if (name == "Contempt" && !value.empty()) {
                const int contempt = std::max(-100, std::min(100, std::stoi(value)));
                if (contempt != 0)
                    emit("info string Contempt ignored; draw scores are neutral");
            }
            else if (name == "Aggression" && !value.empty()) {
                const int aggr = std::max(0, std::min(200, std::stoi(value)));
                if (g_aggression != aggr) {
                    g_aggression = aggr;
                    searcher.ownTT.clear();
                    searcher.lastRootColor = -1;
                }
            }
            else if (name == "MoreComplex" && !value.empty()) {
                const int mc = std::max(0, std::min(100, std::stoi(value)));
                if (g_moreComplex != mc) {
                    g_moreComplex = mc;
                    searcher.ownTT.clear();
                    searcher.lastRootColor = -1;
                }
            }
            else if (name == "RapidAttack" && !value.empty()) {
                g_rapidAttack = std::max(0, std::min(100, std::stoi(value)));
            }
            else if (name == "EvalScale" && !value.empty()) {
                const int sc = std::max(0, std::min(800, std::stoi(value)));
                if (g_evalScale != sc) {
                    g_evalScale = sc;
                    searcher.ownTT.clear();
                }
            }
            else if (name == "RFP_Mult" && !value.empty()) g_rfpMult = std::max(30, std::min(220, std::stoi(value)));
            else if (name == "RFP_Imp" && !value.empty()) g_rfpImp = std::max(0, std::min(150, std::stoi(value)));
            else if (name == "FP_Base" && !value.empty()) g_fpBase = std::max(10, std::min(240, std::stoi(value)));
            else if (name == "FP_Imp" && !value.empty()) g_fpImp = std::max(30, std::min(220, std::stoi(value)));
            else if (name == "FP_NoImp" && !value.empty()) g_fpNoImp = std::max(20, std::min(180, std::stoi(value)));
            else if (name == "Razor_Mult" && !value.empty()) g_razorMult = std::max(80, std::min(450, std::stoi(value)));
            else if (name == "NMP_Div" && !value.empty()) g_nmpDiv = std::max(60, std::min(400, std::stoi(value)));
            else if (name == "ProbCut_Margin" && !value.empty()) g_probCutMargin = std::max(60, std::min(400, std::stoi(value)));
            else if (name == "LMR_Base" && !value.empty()) { g_lmrBase = std::max(10, std::min(180, std::stoi(value))); initLmrTable(); }
            else if (name == "LMR_Div" && !value.empty()) { g_lmrDiv = std::max(100, std::min(400, std::stoi(value))); initLmrTable(); }
            else if (name == "Asp_Delta" && !value.empty()) g_aspDelta = std::max(5, std::min(60, std::stoi(value)));
            else if (name == "Razor_Base" && !value.empty()) g_razorBase = std::max(50, std::min(300, std::stoi(value)));
            else if (name == "RFP_TtPv" && !value.empty()) g_rfpTtPv = std::max(0, std::min(100, std::stoi(value)));
            else if (name == "NMP_Base" && !value.empty()) g_nmpBase = std::max(2, std::min(5, std::stoi(value)));
            else if (name == "QS_Delta" && !value.empty()) g_qsDelta = std::max(80, std::min(450, std::stoi(value)));
            else if (name == "LMP_BaseImp" && !value.empty()) g_lmpBaseImp = std::max(2, std::min(12, std::stoi(value)));
            else if (name == "LMP_BaseNoImp" && !value.empty()) g_lmpBaseNoImp = std::max(1, std::min(8, std::stoi(value)));
            else if (name == "FP_HistDiv" && !value.empty()) g_fpHistDiv = std::max(16, std::min(256, std::stoi(value)));
            else if (name == "HistPrune_Mult" && !value.empty()) g_histPruneMult = std::max(600, std::min(3600, std::stoi(value)));
            else if (name == "QuietSEE_Mult" && !value.empty()) g_quietSeeMult = std::max(10, std::min(80, std::stoi(value)));
            else if (name == "CapSEE_Mult" && !value.empty()) g_capSeeMult = std::max(20, std::min(160, std::stoi(value)));
            else if (name == "CapSEE_HistDiv" && !value.empty()) g_capSeeHistDiv = std::max(8, std::min(128, std::stoi(value)));
            else if (name == "SE_Margin" && !value.empty()) g_seMargin = std::max(100, std::min(350, std::stoi(value)));
            else if (name == "SE_DblMargin" && !value.empty()) g_seDblMargin = std::max(5, std::min(80, std::stoi(value)));
            else if (name == "LMR_HistDiv" && !value.empty()) g_lmrHistDiv = std::max(2, std::min(12, std::stoi(value)));
            else if (name == "LMR_CutNode" && !value.empty()) g_lmrCutNode = std::max(256, std::min(2048, std::stoi(value)));
            else if (name == "LMR_TtPv" && !value.empty()) g_lmrTtPv = std::max(256, std::min(2048, std::stoi(value)));
            else if (name == "LMR_NoImp" && !value.empty()) g_lmrNoImp = std::max(256, std::min(2048, std::stoi(value)));
            else if (name == "LMR_Killer" && !value.empty()) g_lmrKiller = std::max(256, std::min(2048, std::stoi(value)));
            else if (name == "LMR_TtCap" && !value.empty()) g_lmrTtCap = std::max(256, std::min(2048, std::stoi(value)));
            else if (name == "Hist_Mult" && !value.empty()) g_histMult = std::max(10, std::min(60, std::stoi(value)));
            else if (name == "Hist_Max" && !value.empty()) g_histMax = std::max(600, std::min(3000, std::stoi(value)));
            else if (name == "Corr_Clamp" && !value.empty()) g_corrClamp = std::max(60, std::min(320, std::stoi(value)));
            else if (name == "Corr_Div" && !value.empty()) g_corrDiv = std::max(12, std::min(64, std::stoi(value)));
            else if (name == "CapHist_OrdDiv" && !value.empty()) g_capHistOrdDiv = std::max(8, std::min(128, std::stoi(value)));
            else if (name == "HKPMatAnchor" && !value.empty()) {
                g_hkpMatAnchor = std::max(0, std::min(200, std::stoi(value)));
                searcher.ownTT.clear();
            }
            else if (name == "SyzygyPath") {
                std::string info;
                configureSyzygy(value == "<empty>" ? "" : value, info);
                emit("info string " + info);
            }
            else if (name == "ScarFile") {
                loadScarFile(value);
                emit("info string " + g_scarInfo);
            }
            else if (name == "Clear Hash") { searcher.ownTT.clear(); searcher.clearHeuristics(); searcher.lastRootColor = -1; }
            else if (name == "EvalFile" && !value.empty()) {
                if (!loadNNUE(value)) g_nnueInfo = "NNUE load FAILED: " + value + " (" + g_nnueError + ")";
                searcher.ownTT.clear();
                emit("info string " + g_nnueInfo);
            } else if (name == "EvalFile2") {
                if (!loadSecondNNUE(value))
                    g_nnueInfo2 = "NNUE2 load FAILED: " + value + " (" + g_nnueError + ")";
                searcher.ownTT.clear();
                emit("info string " + g_nnueInfo2);
            } else if (name == "Ponder") {
                g_uciPonderOpt = (value == "true");
            } else if (name == "UCI_ShowWDL") {
                g_showWdl = (value == "true");
            } else if (name == "UseNNUE") {
                g_useNNUE = (value == "true") &&
                    (g_nnue.h > 0 || g_bucketedNNUE.h > 0 || g_useNNUE768 || g_useHKP64);
                g_nnGen++;
                searcher.ownTT.clear();
            }
        } else if (cmd == "ucinewgame") {
            stopSearch();
            searcher.ownTT.clear();
            searcher.lastRootColor = -1;
            searcher.clearHeuristics();
            for (auto& h : g_helpers) h->clearHeuristics();
            board.setFen(START_FEN);
            searcher.keys = {board.key};
            posBad = false;
        } else if (cmd == "position") {
            stopSearch();
            std::string tok, fen;
            posBad = false;
            is >> tok;
            if (tok == "startpos") fen = START_FEN;
            else if (tok == "fen") {
                while (is >> tok && tok != "moves") fen += tok + " ";
            }
            if (!board.setFen(fen)) { board.setFen(START_FEN); posBad = true; }
            searcher.keys = {board.key};
            if (tok != "moves") is >> tok;  // consume "moves" if present
            std::string mv;
            while (is >> mv) {
                if (!applyMoveStr(board, mv)) { posBad = true; break; }
                searcher.keys.push_back(board.key);
            }
        } else if (cmd == "go") {
            stopSearch();
            int depth = 64;
            double movetime = -1, wtime = -1, btime = -1, winc = 0, binc = 0;
            int movestogo = 0;
            long long nodeLim = -1;
            bool infinite = false, isPonder = false, doPerft = false, restrictRootMoves = false;
            std::string tok;
            std::vector<std::string> goArgs;
            while (is >> tok) goArgs.push_back(tok);
            std::vector<std::string> rootMoveTokens;
            for (size_t i = 0; i < goArgs.size();) {
                tok = goArgs[i++];
                if (tok == "searchmoves") {
                    restrictRootMoves = true;
                    while (i < goArgs.size() && !isGoParameter(goArgs[i]))
                        rootMoveTokens.push_back(goArgs[i++]);
                } else if (tok == "depth" && i < goArgs.size()) depth = std::stoi(goArgs[i++]);
                else if (tok == "movetime" && i < goArgs.size()) movetime = std::stod(goArgs[i++]);
                else if (tok == "wtime" && i < goArgs.size()) wtime = std::stod(goArgs[i++]);
                else if (tok == "btime" && i < goArgs.size()) btime = std::stod(goArgs[i++]);
                else if (tok == "winc" && i < goArgs.size()) winc = std::stod(goArgs[i++]);
                else if (tok == "binc" && i < goArgs.size()) binc = std::stod(goArgs[i++]);
                else if (tok == "movestogo" && i < goArgs.size()) movestogo = std::stoi(goArgs[i++]);
                else if (tok == "nodes" && i < goArgs.size()) nodeLim = std::stoll(goArgs[i++]);
                else if (tok == "infinite") infinite = true;
                else if (tok == "ponder") isPonder = true;
                else if (tok == "perft" && i < goArgs.size()) { doPerft = true; depth = std::stoi(goArgs[i++]); }
            }
            if (doPerft) {
                emit("nodes " + std::to_string(perft(board, std::max(1, depth))));
                continue;
            }
            std::vector<Move> rootMoves;
            if (restrictRootMoves) {
                rootMoves = parseSearchMoves(board, rootMoveTokens);
                if (rootMoves.empty()) {
                    emit("info string searchmoves contains no legal moves");
                    emit("bestmove 0000");
                    continue;
                }
            }
            double soft = 1e18, hard = 1e18;
            double myTime = board.stm == WHITE ? wtime : btime;
            double inc = board.stm == WHITE ? winc : binc;
            const bool incrementalClock = movetime < 0 && myTime >= 0 && inc > 0;
            if (myTime >= 0) myTime = std::max(1.0, myTime - g_moveOverhead);
            if (movetime >= 0) {
                soft = hard = std::max(1.0, movetime - 10);
            } else if (myTime >= 0) {
                const int pieces = popcount(board.all);
                const double reserve = std::min(65.0, std::max(myTime * 0.05, std::min(myTime * 0.40, 55.0)));
                const double safeTime = std::max(1.0, myTime - reserve);
                if (inc > 0) {
                    // Spend more time in Blitz/Rapid/Classical when clock is healthy, while keeping a reserve for long games & low clock.
                    const bool healthyClock = (safeTime > 15000.0);
                    const bool longIncGame = (safeTime > 30000.0 && inc >= 1000.0);
                    const double movesLeft = movestogo > 0 ? movestogo + 1.0 :
                        longIncGame  ? (pieces >= 24 ? 34.0 : pieces >= 14 ? 28.0 : 22.0) :
                        healthyClock ? (pieces >= 24 ? 20.0 : pieces >= 14 ? 16.0 : 13.0)
                                     : (pieces >= 24 ? 26.0 : pieces >= 14 ? 21.0 : 17.0);
                    const double opt = safeTime / movesLeft + inc;
                    const double softFactor = (g_feat & 4096) ? (safeTime < 8000.0 ? 0.55 : healthyClock ? 1.05 : 0.72) : 0.75;
                    soft = opt * softFactor;
                    const double hardFrac = (safeTime < 5000.0) ? 0.22 : !healthyClock ? 0.30 : 0.45;
                    hard = std::max(1.0, std::min(opt * (healthyClock ? 3.2 : 2.2), safeTime * hardFrac));
                } else {
                    const double movesLeftNoInc = (safeTime <= 70000) ? 32.0 : 20.0;
                    const double opt = safeTime / (movestogo > 0 ? movestogo + 1 : movesLeftNoInc);
                    if (g_feat & 4096) {
                        double scale = safeTime < 3000 ? 0.22 : safeTime < 8000 ? 0.34 : safeTime < 20000 ? 0.52 : safeTime < 45000 ? 0.72 : 0.88;
                        soft = opt * scale;
                        hard = std::max(1.0, std::min(opt * 2.4, safeTime * (safeTime < 3000 ? 0.22 : 0.32)));
                    } else {
                        soft = opt * 0.4;
                        hard = std::max(1.0, std::min(opt * 2.5, safeTime * 0.35));
                    }
                }
                if (pieces >= 6 && pieces <= 14 && safeTime > 25000.0) {
                    soft = std::min(safeTime * 0.28, soft * 1.20);
                    hard = std::min(safeTime * 0.38, std::max(soft, hard * 1.15));
                }
                if (myTime >= 30000.0 && inc >= 1000.0)
                    hard = std::min(hard, std::min(safeTime * 0.45,
                        std::max(inc * 1.8, safeTime * 0.12)));
            }
            searcher.nodeLimit = nodeLim > 0 ? (U64)nodeLim : ~0ULL;
            searchIsInfinite = infinite;
            g_ponderHitNs.store(0, std::memory_order_relaxed);
            g_pondering.store(isPonder, std::memory_order_release);
            searcher.wasPonder = isPonder;
            for (auto& h : g_helpers) if (h) h->wasPonder = isPonder;
            Board root = board;
            worker = std::thread([root, depth, soft, hard, infinite, isPonder, restrictRootMoves, rootMoves, incrementalClock]() {
                searcher.rootMovesRestricted = restrictRootMoves;
                searcher.rootMoves = rootMoves;
                // Lazy SMP: helpers search the same root with their own heuristics and the shared TT.
                if ((g_aggression || g_moreComplex) && searcher.lastRootColor != -1 && searcher.lastRootColor != root.stm)
                    searcher.ownTT.clear();
                searcher.lastRootColor = root.stm;
                g_helperStop = false;
                g_helperNodes = 0;
                std::vector<std::thread> helperThreads;
                for (int i = 0; !restrictRootMoves && i < (int)g_helpers.size(); i++) {
                    Search* h = g_helpers[i].get();
                    h->isHelper = true; h->verbose = false; h->helperId = i + 1; h->wasPonder = isPonder;
                    h->tt = &searcher.ownTT; h->keys = searcher.keys; h->nodeLimit = ~0ULL;
                    helperThreads.emplace_back([h, root, depth, hard, incrementalClock]() { h->think(root, depth, 1e18, hard, incrementalClock); });
                }
                Move m = searcher.think(root, depth, soft, hard, incrementalClock);
                g_helperStop = true;
                for (auto& t : helperThreads) t.join();
                if (!restrictRootMoves && !searcher.syzygyRestricted && !searcher.rootVerified && !g_helpers.empty() && searcher.completedDepth > 0 &&
                    std::abs(searcher.completedScore) < MATE - MAX_PLY) {
                    std::vector<const Search*> threads = {&searcher};
                    int minScore = searcher.completedScore;
                    for (const auto& h : g_helpers) {
                        if (h && h->completedDepth > 0 && h->completedMove.from != h->completedMove.to) {
                            threads.push_back(h.get());
                            minScore = std::min(minScore, h->completedScore);
                        }
                    }
                    // If any helper found a forced mate while main didn't, prefer the fastest mate.
                    const Search* mateThread = nullptr;
                    for (const Search* th : threads) {
                        if (th->completedScore >= MATE - MAX_PLY &&
                            (!mateThread || th->completedScore > mateThread->completedScore))
                            mateThread = th;
                    }
                    if (mateThread) {
                        m = mateThread->completedMove;
                        const int sc = mateThread->completedScore;
                        const int mateMoves = sc > 0 ? (MATE - sc + 1) / 2 : -(MATE + sc) / 2;
                        searcher.lastInfoLine = "info depth " + std::to_string(mateThread->completedDepth) +
                                                " " + formatScoreAndWdl(sc, popcount(root.all)) +
                                                " pv " + moveStr(m);
                        emit(searcher.lastInfoLine);
                    } else if (threads.size() > 1) {
                        int64_t votes[64][64][6] = {};
                        for (size_t idx = 0; idx < threads.size(); idx++) {
                            const Search* th = threads[idx];
                            const Move cm = th->completedMove;
                            const int64_t w = (int64_t)(th->completedScore - minScore + 14) * std::max(1, th->completedDepth)
                                              + (idx == 0 ? 2 * th->completedDepth : 0);
                            votes[cm.from][cm.to][cm.promo] += w;
                        }
                        int64_t bestVotes = votes[m.from][m.to][m.promo];
                        for (const Search* th : threads) {
                            const Move cm = th->completedMove;
                            if (searcher.rootScar[cm.from][cm.to][cm.promo] < 0) continue;
                            if (votes[cm.from][cm.to][cm.promo] > bestVotes) {
                                bestVotes = votes[cm.from][cm.to][cm.promo];
                                m = cm;
                            }
                        }
                    }
                }
                Move ponderMove;
                if (m.from != m.to) {
                    Board afterBest = root;
                    afterBest.make(m);
                    Move cand;
                    if (sameMove(m, searcher.completedMove) && searcher.pvLen[0] >= 2) {
                        cand = searcher.pv[0][1];
                    } else {
                        for (const auto& h : g_helpers) {
                            if (h && sameMove(m, h->completedMove) && h->pvLen[0] >= 2) {
                                cand = h->pv[0][1];
                                break;
                            }
                        }
                    }
                    if (cand.from == cand.to) {
                        TTEntry te;
                        if (searcher.ownTT.probe(afterBest.key, te)) cand = te.move;
                    }
                    if (cand.from != cand.to && afterBest.half < 100 && !insufficientMaterial(afterBest)) {
                        MoveList oppLegal;
                        afterBest.genLegal(oppLegal);
                        for (int i = 0; i < oppLegal.n; i++) {
                            if (sameMove(oppLegal.m[i], cand)) {
                                ponderMove = oppLegal.m[i];
                                break;
                            }
                        }
                    }
                }
                searcher.rootMovesRestricted = false;
                searcher.rootMoves.clear();
                // UCI: an infinite or un-hit ponder search must not report bestmove until "stop" or "ponderhit".
                if (infinite || g_pondering.load(std::memory_order_acquire))
                    while ((infinite || g_pondering.load(std::memory_order_acquire)) &&
                           !g_stop.load(std::memory_order_acquire))
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                if (isPonder && !g_stop.load(std::memory_order_acquire) && !searcher.lastInfoLine.empty())
                    emit(searcher.lastInfoLine);
                std::string bm = std::string("bestmove ") + (m.from == m.to ? "0000" : moveStr(m));
                if (m.from != m.to && ponderMove.from != ponderMove.to)
                    bm += " ponder " + moveStr(ponderMove);
                emit(bm);
            });
        } else if (cmd == "ponderhit") {
            g_ponderHitNs.store(nowSteadyNs(), std::memory_order_release);
            g_pondering.store(false, std::memory_order_release);
        } else if (cmd == "stop") {
            stopSearch();
        } else if (cmd == "status") {  // helper for test harnesses: game state of the current position
            MoveList ml;
            board.genLegal(ml);
            std::string s;
            if (posBad) s = "illegal";
            else if (ml.n == 0) s = board.inCheck(board.stm) ? "checkmate" : "stalemate";
            else if (board.half >= 100) s = "fifty";
            else if (insufficientMaterial(board)) s = "insufficient";
            else s = "ongoing";
            emit(s + " " + std::to_string(board.key));
        } else if (cmd == "quit") {
            stopSearch();
            return;
        }
    }
    // stdin closed (e.g. piped input): let a finite search finish, interrupt an infinite/ponder one.
    if (searchIsInfinite || g_pondering.load(std::memory_order_acquire)) {
        g_pondering.store(false, std::memory_order_release);
        g_stop.store(true, std::memory_order_release);
    }
    if (worker.joinable()) worker.join();
}


// ---------- Self-play data generation (training data for NNUE) ----------
// Output: one line per position:  <fen> | <score, centipawns, White's point of view> | <result: 1.0 / 0.5 / 0.0, White's view>
std::string boardFen(const Board& b) {
    static const char* pcs = "pnbrqk";
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int e = 0;
        for (int f = 0; f < 8; f++) {
            int sq = r * 8 + f, p = b.mb[sq];
            if (p == NO_PIECE) { e++; continue; }
            if (e) { s += char('0' + e); e = 0; }
            char ch = pcs[p];
            if (b.occ[WHITE] & bit(sq)) ch = (char)toupper(ch);
            s += ch;
        }
        if (e) s += char('0' + e);
        if (r) s += '/';
    }
    s += b.stm == WHITE ? " w " : " b ";
    std::string c;
    if (b.castling & WK) c += (g_chess960 ? char('A' + (g_castle.rook[WHITE][0] & 7)) : 'K');
    if (b.castling & WQ) c += (g_chess960 ? char('A' + (g_castle.rook[WHITE][1] & 7)) : 'Q');
    if (b.castling & BK) c += (g_chess960 ? char('a' + (g_castle.rook[BLACK][0] & 7)) : 'k');
    if (b.castling & BQ) c += (g_chess960 ? char('a' + (g_castle.rook[BLACK][1] & 7)) : 'q');
    s += c.empty() ? "-" : c;
    s += ' ';
    if (b.ep >= 0) { s += char('a' + b.ep % 8); s += char('1' + b.ep / 8); } else s += '-';
    s += " " + std::to_string(b.half) + " " + std::to_string(b.full);
    return s;
}

// 0 = ongoing, 1 = White wins, 2 = Black wins, 3 = draw. `hist` holds the keys of every position so far, including this one.
int gameState(const Board& b, const std::vector<U64>& hist) {
    MoveList ml;
    b.genLegal(ml);
    if (ml.n == 0) return b.inCheck(b.stm) ? (b.stm == WHITE ? 2 : 1) : 3;
    if (b.half >= 100 || insufficientMaterial(b)) return 3;
    int rep = 0;
    for (U64 k : hist) if (k == b.key) rep++;
    return rep >= 3 ? 3 : 0;
}

// Positions before this game ply (random opening included) are searched but not recorded: right after the random
// opening the position is often tactically noisy and the labels are unreliable.
constexpr int DG_MIN_RECORD_PLY = 16;

// Early adjudication with Syzygy WDL when the tables are loaded and the position is in range.
// 0 = undecided, 1 = White wins, 2 = Black wins, 3 = draw.
int adjudicateTB(const Board& b) {
    if (!syzygyInRange(b) || b.castling != 0) return 0;
    const unsigned wdl = probeSyzygyWdl(b);
    if (wdl == TB_RESULT_FAILED) return 0;
    if (wdl == TB_DRAW || wdl == TB_CURSED_WIN || wdl == TB_BLESSED_LOSS) return 3;  // cursed/blessed = 50-move draws
    if (b.half > 30) return 0;  // a plain win after a long non-zeroing streak may already be spoiled by the 50-move rule
    return (wdl == TB_WIN) == (b.stm == WHITE) ? 1 : 2;
}

// Without tablebases: a bare king against king + queen/rook is a trivial win once the search agrees (the score guard keeps
// hanging pieces and stalemate tricks from being adjudicated), and a pawnless ending of <= 4 pieces that the search keeps
// seeing as level is a draw. `white` is the search score from White's view; `levelCnt` counts consecutive level plies.
int adjudicateSmall(const Board& b, int white, int& levelCnt) {
    if (popcount(b.all) > 4) { levelCnt = 0; return 0; }
    for (int c = 0; c < 2; c++) {
        const bool bareLoser = b.occ[c ^ 1] == b.pc[c ^ 1][KING];
        if (bareLoser && (b.pc[c][QUEEN] | b.pc[c][ROOK]) && (c == WHITE ? white : -white) >= 600) return c == WHITE ? 1 : 2;
    }
    const bool pawnless = !(b.pc[WHITE][PAWN] | b.pc[BLACK][PAWN]);
    levelCnt = (pawnless && std::abs(white) <= 10) ? levelCnt + 1 : 0;
    return levelCnt >= 8 ? 3 : 0;
}

struct DataGenCfg { long long games = 100, nodes = 5000; std::string out = "data.txt"; int threads = 1; U64 seed = 1; };
std::mutex dgMutex;
std::atomic<long long> dgGames{0}, dgPositions{0};

void dgWorker(int tid, const DataGenCfg& cfg, std::ofstream& out, long long myGames) {
    std::mt19937_64 rng(cfg.seed * 1000003ULL + (U64)tid * 7919ULL + 17);
    auto S = std::make_unique<Search>();
    S->verbose = false;
    S->ownTT.resize(16);
    for (long long g = 0; g < myGames; g++) {
        Board b;
        std::vector<U64> hist;
        // 1) random opening (8-9 plies), rejected if the position is already lopsided
        while (true) {
            b.setFen(START_FEN);
            hist = {b.key};
            int plies = 8 + (int)(rng() % 2);
            bool ok = true;
            for (int i = 0; i < plies && ok; i++) {
                MoveList ml;
                b.genLegal(ml);
                if (ml.n == 0) { ok = false; break; }
                b.make(ml.m[rng() % ml.n]);
                hist.push_back(b.key);
            }
            if (!ok || gameState(b, hist) != 0) continue;
            S->ownTT.clear();
            S->keys = hist;
            S->nodeLimit = 20000;
            S->think(b, 10, 1e18, 1e18);
            if (std::abs(S->lastScore) <= 300) break;
        }
        // 2) self-play at a fixed node count
        struct Rec { std::string fen; int white; };
        std::vector<Rec> recs;
        int res = 3, winCnt = 0, drawCnt = 0, levelCnt = 0;
        S->ownTT.clear();
        while (true) {
            int st = gameState(b, hist);
            if (st) { res = st; break; }
            if (hist.size() > 600) { res = 3; break; }
            if (const int tb = adjudicateTB(b)) { res = tb; break; }  // known result: don't waste a search on it
            S->keys = hist;
            S->nodeLimit = (U64)cfg.nodes;
            Move m = S->think(b, 64, 1e18, 1e18);
            int sc = S->lastScore;  // side-to-move view
            int white = b.stm == WHITE ? sc : -sc;
            if (std::abs(sc) >= MATE - MAX_PLY) { res = ((sc > 0) == (b.stm == WHITE)) ? 1 : 2; break; }
            const bool noisy = (m.flags & (F_CAPTURE | F_EP)) || m.promo;
            const int gamePly = (int)hist.size() - 1;  // plies played since the start position, random opening included
            if (gamePly >= DG_MIN_RECORD_PLY && !noisy && !b.inCheck(b.stm)) recs.push_back({boardFen(b), white});
            winCnt = std::abs(white) >= 2000 ? winCnt + 1 : 0;
            if (winCnt >= 6) { res = white > 0 ? 1 : 2; break; }
            drawCnt = (hist.size() > 100 && std::abs(white) <= 8) ? drawCnt + 1 : 0;
            if (drawCnt >= 16) { res = 3; break; }
            if (const int small = adjudicateSmall(b, white, levelCnt)) { res = small; break; }
            b.make(m);
            hist.push_back(b.key);
        }
        const char* rs = res == 1 ? "1.0" : res == 2 ? "0.0" : "0.5";
        {
            std::lock_guard<std::mutex> lk(dgMutex);
            for (auto& r : recs) out << r.fen << " | " << r.white << " | " << rs << "\n";
            out.flush();
        }
        dgPositions += (long long)recs.size();
        long long done = ++dgGames;
        if (done % 50 == 0) std::cerr << "games " << done << "/" << cfg.games << "  positions " << dgPositions << std::endl;
    }
}

int runDatagen(const DataGenCfg& cfg) {
    std::ofstream out(cfg.out, std::ios::app);
    if (!out) { std::cerr << "Cannot open " << cfg.out << "\n"; return 1; }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < cfg.threads; t++) {
        long long mine = cfg.games / cfg.threads + (t < cfg.games % cfg.threads ? 1 : 0);
        th.emplace_back(dgWorker, t, std::cref(cfg), std::ref(out), mine);
    }
    for (auto& t : th) t.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "Done: " << dgGames << " games, " << dgPositions << " positions in " << (long long)sec << "s ("
              << (long long)(dgPositions / std::max(sec, 1e-9)) << " positions/s)\n";
    return 0;
}

int main(int argc, char** argv) {
    initTables();
    searcher.ownTT.resize(32);
    if (const char* f = std::getenv("FEATURES")) g_feat = std::atoi(f);
    if (const char* e = std::getenv("EVALFILE")) {  // e.g. `set EVALFILE=nnue.bin` also works for datagen / eval / search
        if (!loadNNUE(e)) { std::cerr << "Cannot load EVALFILE " << e << " (" << g_nnueError << ")\n"; return 1; }
    }
    if (const char* sz = std::getenv("SYZYGYPATH")) {  // CLI modes (datagen / search / bench) can use tablebases too
        std::string info;
        if (!configureSyzygy(sz, info)) { std::cerr << info << "\n"; return 1; }
        std::cerr << info << "\n";
    }
    auto autoLoadDefaultNNUE = [&]() {
        if (g_useNNUE) return;
        std::string exe = argv[0] ? argv[0] : "", dir;
        size_t cut = exe.find_last_of("/\\");
        if (cut != std::string::npos) dir = exe.substr(0, cut + 1);
        const std::string candidates[] = {
            dir + "models/nnue_v6_16hm_h1024_800sb.bin",
            "models/nnue_v6_16hm_h1024_800sb.bin",
            dir + "nnue_v6_16hm_h1024_800sb.bin",
            "nnue_v6_16hm_h1024_800sb.bin",
        };
        for (const auto& c : candidates) {
            if (!c.empty() && loadNNUE(c)) break;
        }
        if (!g_useNNUE) {
#ifdef EMBED_NNUE
            loadEmbeddedNNUE();
#endif
        }
        if (!g_useNNUE) {
            const std::string fallback[] = {
                dir + "models/nnue_v4_h768.bin",
                "models/nnue_v4_h768.bin",
                dir + "nnue.bin",
                "nnue.bin",
            };
            for (const auto& c : fallback) {
                if (!c.empty() && loadNNUE(c)) break;
            }
        }
        if (g_scars.empty() && !dir.empty() && std::filesystem::exists(dir + "scars.txt")) {
            loadScarFile(dir + "scars.txt");
        }
    };
    auto loadSecondNNUEFromEnv = [&]() {
        const char* e = std::getenv("EVALFILE2");
        if (!e || !*e) return true;
        if (loadSecondNNUE(e)) return true;
        std::cerr << "Cannot load EVALFILE2 " << e << " (" << g_nnueError << ")\n";
        return false;
    };

    if (argc == 1) {
        autoLoadDefaultNNUE();
        if (!loadSecondNNUEFromEnv()) return 1;
        uciLoop();
        return 0;
    }

    std::string mode = argv[1];
    if (mode == "bench" || mode == "eval" || mode == "search" || mode == "nnue-eval")
        autoLoadDefaultNNUE();
    if (!loadSecondNNUEFromEnv()) return 1;
    if (mode == "bench") {  // fixed-depth search over a position set: node count = signature, nps = speed
        static const char* fens[] = {
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
            "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
            "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"};
        int d = argc > 2 ? std::stoi(argv[2]) : 9;
        U64 total = 0; double ms = 0;
        searcher.verbose = false;
        for (auto f : fens) {
            Board b; b.setFen(f);
            searcher.ownTT.clear();
            searcher.keys = {b.key};
            searcher.think(b, d, 1e18, 1e18);
            total += searcher.nodes; ms += searcher.elapsedMs();
        }
        std::cout << "Nodes: " << total << "  Time: " << (long long)ms << "ms  NPS: "
                  << (U64)(total * 1000.0 / std::max(ms, 1.0)) << "\n";
        return 0;
    }
    if (mode == "datagen") {  // datagen <games> <nodes> <outfile> [threads] [seed]
        if (argc < 5) { std::cerr << "Usage: " << argv[0] << " datagen <games> <nodes> <outfile> [threads] [seed]\n"; return 1; }
        DataGenCfg cfg;
        cfg.games = std::stoll(argv[2]); cfg.nodes = std::stoll(argv[3]); cfg.out = argv[4];
        if (argc > 5) cfg.threads = std::max(1, std::stoi(argv[5]));
        if (argc > 6) cfg.seed = (U64)std::stoull(argv[6]);
        return runDatagen(cfg);
    }
    const bool pureNNUEEval = mode == "nnue-eval";
    if (argc < 3 || (mode != "perft" && mode != "divide" && mode != "search" &&
                     mode != "eval" && !pureNNUEEval)) {
        std::cerr << "Usage: " << argv[0] << "                  (UCI mode)\n"
                  << "       " << argv[0] << " perft|divide|search|eval <depth> [fen] | nnue-eval <fen> | bench [depth] | datagen <games> <nodes> <out> [threads] [seed]\n";
        return 1;
    }
    Board b;
    const char* fen = pureNNUEEval ? argv[2] : (argc > 3 ? argv[3] : START_FEN);
    if (!b.setFen(fen)) { std::cerr << "Bad FEN\n"; return 1; }

    if (pureNNUEEval) {
        if (!g_useNNUE) {
            std::cerr << "No NNUE loaded; set EVALFILE to an LCNNUE01, BCNN, or NNUE768 network.\n";
            return 1;
        }
        std::cout << nnueEvalFull(b) << "\n";
        return 0;
    }

    int depth = std::stoi(argv[2]);
    if (mode == "eval") { std::cout << evaluate(b) << "\n"; return 0; }
    if (mode == "search") {
        searcher.keys = {b.key};
        Move m = searcher.think(b, depth, 1e18, 1e18);
        std::cout << "bestmove " << moveStr(m) << "\n";
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    U64 total = 0;
    if (mode == "divide") {
        MoveList ml;
        b.genLegal(ml);
        for (int i = 0; i < ml.n; i++) {
            Board c = b;
            c.make(ml.m[i]);
            U64 n = depth == 1 ? 1 : perft(c, depth - 1);
            std::cout << moveStr(ml.m[i]) << ": " << n << "\n";
            total += n;
        }
    } else {
        total = perft(b, depth);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Nodes: " << total << "  Time: " << sec << "s  NPS: "
              << (sec > 0 ? (U64)(total / sec) : 0) << "\n";
    return 0;
}