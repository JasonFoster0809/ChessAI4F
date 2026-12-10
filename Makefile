CXX ?= g++
CC ?= gcc
CXXFLAGS ?= -std=c++17 -O3 -march=native -flto -mpopcnt -pthread
CFLAGS ?= -O2
LDFLAGS ?=
EMBED_NNUE ?= 1

ifeq ($(OS),Windows_NT)
	EXE ?= bitchess.exe
	LDFLAGS += -static
else
	EXE ?= bitchess
endif

NNUE_DEFINES :=
ifeq ($(EMBED_NNUE),1)
	NNUE_DEFINES += -DEMBED_NNUE
endif

.PHONY: all clean

all: $(EXE)

tbprobe.o: third_party/fathom/tbprobe.c
	$(CC) $(CFLAGS) -Ithird_party/fathom -c $< -o $@

$(EXE): main_v091.cpp tbprobe.o models/nnue_v3_h768.bin
	$(CXX) $(CXXFLAGS) $(NNUE_DEFINES) -Ithird_party/fathom -o $@ main_v091.cpp tbprobe.o $(LDFLAGS)

clean:
	rm -f tbprobe.o $(EXE) bitchess bitchess.exe
