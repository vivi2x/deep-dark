# Builds the search program of a biome repository, whose Makefile sets
#   PROGRAM       name of the program without -search
#   STYLE         zones or places
#   PLACE, SIZE   a known place, "SEED X Z" in blocks, and its size in blocks^2 for `make check`
# The game rounds after every multiplication and every addition. A compiler that fuses the two into one instruction rounds only
# once, and the world generation is then off in the last bits: hence -ffp-contract=off for everything.
OPT      ?= -O3 -march=native
FLAGS    := $(OPT) -ffp-contract=off
# Windows, with the GCC of MSYS2. It aligns the stack to 16 bytes only, so moves of 32 bytes must not ask for more; processors with
# AVX do both equally fast. The programs then need no DLL but those of Windows.
WINDOWS  := $(findstring mingw,$(shell $(CXX) -dumpmachine))
ifneq ($(WINDOWS),)
FLAGS    += -Wa,-muse-unaligned-vector-move -static -Wl,--stack,8388608
LIBS     := -lws2_32
endif
# A place search for a biome with a kNoise takes its seeds from the gate of pair/, as the zone search does.
PAIR     := $(if $(filter zones,$(STYLE)),yes,$(shell grep -lE '^[^/]*\bkNoise *\[' biome.hpp))
INCLUDES := -I. -Icore $(if $(PAIR),-Icore/pair )-Icore/$(STYLE) -DPROGRAM='"$(PROGRAM)"'
CXXFLAGS := $(FLAGS) -std=c++20 -Wall -Wextra -Wno-psabi -pthread $(INCLUDES) $(if $(WINDOWS),-D__USE_MINGW_ANSI_STDIO=1 -DNOMINMAX -D_WIN32_WINNT=0x0A00)
HEADERS  := $(wildcard *.hpp core/*.hpp core/pair/*.hpp core/$(STYLE)/*.hpp core/gpu/*.hpp core/gpu/*.cuh core/*/*.cl) build/flags
GATE     := build/gate.o
# CORE: the gate, and what runs on graphics cards: for each NAME in ON_CARD, NAME.cl, NAME_opencl.cpp and NAME_cuda.cu
ifneq ($(PAIR),)
ON_CARD  := gate
CORE     := $(GATE) build/backend.o
else
ON_CARD  := scan
# A world score with a kLookGain runs on cards, limits alone where the constant kOnCards says so.
GATE     += $(if $(shell grep -lE '^[^/]*\bkLookGain *=' biome.hpp),build/pair_score.o,build/world_score.o)
CARD_GATE := $(shell echo 'static_assert(gate::kOnCards);' | \
              $(CXX) $(CXXFLAGS) -x c++ -w -include core/places/gate.hpp -fsyntax-only - 2>/dev/null && echo yes)
ifneq ($(CARD_GATE),)
ON_CARD  += gate
CORE     := $(addprefix build/,backend.o card_gate.o)
else
CORE     := build/no_card_gate.o
endif
CORE     += $(GATE) $(addprefix build/,card_scan.o half_spaces.o place_scan.o calibration.o tables.o rule.o)
endif
ifeq ($(STYLE),places)
SEARCHER := build/searcher.o $(if $(PAIR),$(addprefix build/,site_finder.o pair_scan.o rule.o))
RULE     := build/rule.o
# Only a biome with a kBand has a second way to find places.
BAND     := $(shell grep -lE '^[^/]*\bkBand *[{=]' biome.hpp)
ifneq ($(BAND),)
SEARCHER += build/band_finder.o
endif
# A biome that is measured below the ground has a Shape, and its own checks.
RULE_TESTS := $(if $(wildcard shape.hpp),depth_table depth_tiles,rule_table tile_flood)
else
SEARCHER := $(addprefix build/,searcher.o zones.o world_scan.o)
endif
CARD_DIR := core/$(if $(PAIR),pair,places)
vpath %.cpp core $(if $(PAIR),core/pair) core/$(STYLE) core/gpu
vpath %.cu $(CARD_DIR) core/gpu

# Graphics cards: whatever this computer can build for. OPENCL=0 or CUDA=0 leaves one out; CUDA=/path names the folder of
# the CUDA toolkit, ARCH the card to build for if it is not the one in this computer.
ARCH     ?= -arch=native
CUDA_LIBS = -L$(CUDA)/lib64 -L$(CUDA)/lib -lcudart_static -ldl -lrt
# On Windows CUDA needs Microsoft's compiler, which does not know GCC's vector types: NVIDIA's cards run the OpenCL code there.
ifneq ($(WINDOWS),)
CUDA     := 0
endif
ifeq ($(origin CUDA),undefined)
NVCC     := $(firstword $(shell command -v nvcc 2>/dev/null) $(wildcard /usr/local/cuda/bin/nvcc /opt/cuda/bin/nvcc))
# nvcc may be a link or a script: it knows itself where its toolkit is.
CUDA     := $(if $(NVCC),$(or $(realpath $(shell $(NVCC) --dryrun -x cu /dev/null 2>&1 | sed -n 's/^#$$ TOP=//p')),$(patsubst %/bin/nvcc,%,$(NVCC))))
# An old or incomplete toolkit must not stop the build.
ifneq ($(CUDA),)
CUDA_WORKS := $(shell d=$$(mktemp -d) && echo '__global__ void k() {} int main() { int n; return cudaGetDeviceCount(&n); }' > $$d/try.cu && \
              ($(CUDA)/bin/nvcc -std=c++20 -allow-unsupported-compiler -include cuda_runtime.h -c $$d/try.cu -o $$d/try.o && \
               $(CXX) $$d/try.o $(CUDA_LIBS) -o $$d/try) >/dev/null 2>&1 && echo yes; rm -r $$d)
ifeq ($(CUDA_WORKS),)
NO_CUDA  := ; $(NVCC) cannot build a small CUDA program with -std=c++20
CUDA     := 0
endif
endif
endif
ifneq ($(filter-out 0,$(CUDA)),)
CXXFLAGS += -DWITH_CUDA
CORE     += $(ON_CARD:%=build/%_cuda.o)
CARD_LIST := build/cards_cuda.o
LIBS     += $(CUDA_LIBS)
endif
ifeq ($(origin OPENCL),undefined)
OPENCL   := $(if $(WINDOWS),$(if $(findstring /,$(shell $(CXX) -print-file-name=libOpenCL.dll.a)),1,0),$(shell \
              echo 'int main() { return clGetPlatformIDs(0, 0, 0); }' | \
              $(CXX) -x c++ -w -include CL/cl.h - -lOpenCL -o /dev/null 2>/dev/null && echo 1 || echo 0))
endif
ifeq ($(OPENCL),1)
CXXFLAGS += -DWITH_OPENCL
CORE     += $(ON_CARD:%=build/%_opencl.o)
LIBS     += $(if $(WINDOWS),-l:libOpenCL.dll.a,-lOpenCL)
endif
CARDS    := $(if $(findstring -DWITH_CUDA,$(CXXFLAGS)),CUDA) $(if $(findstring -DWITH_OPENCL,$(CXXFLAGS)),OpenCL)

# A folder that did not come from git, a ZIP for example, may lack MC-Measure: the search then says that nothing confirms its finds.
CONFIRM  := $(if $(wildcard MC-Measure/measure.c .git),bin/mcmeasure)

.PHONY: all check data reference clean force
all: bin/$(PROGRAM)-search bin/flood $(CONFIRM)
	@echo 'built for graphics cards with: $(if $(strip $(CARDS)),$(strip $(CARDS)),nothing, see Building in core/README.md)$(NO_CUDA)'

bin:
	mkdir -p $@
build:
	mkdir -p $@

# Changes only if the settings change; everything is then built again.
build/flags: force | build
	@echo '$(CXX) $(CXXFLAGS) $(CUDA) $(ARCH)' | cmp -s - $@ || echo '$(CXX) $(CXXFLAGS) $(CUDA) $(ARCH)' > $@

build/%.o: %.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/system.o: core/system$(if $(WINDOWS),_windows).cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -c $< -o $@
bin/$(PROGRAM)-search: $(addprefix build/,main.o cards.o options.o measurer.o confirmer.o system.o network.o) $(CARD_LIST) $(SEARCHER) $(CORE) | bin
	$(CXX) $(CXXFLAGS) $^ $(LIBS) -o $@

# nvcc hands FLAGS on to the host compiler. It refuses compilers newer than itself without the -allow flag. Warning 1675 is
# about GCC's own pragmas.
build/%_cuda.o: %_cuda.cu $(HEADERS) | build
	$(CUDA)/bin/nvcc -std=c++20 $(ARCH) $(if $(filter scan,$*),-fmad=false) -allow-unsupported-compiler -diag-suppress 1675 -forward-unknown-to-host-compiler \
	    $(FLAGS) $(INCLUDES) -c $< -o $@

# The OpenCL code becomes a string in the program.
$(ON_CARD:%=build/%_cl.h): build/%_cl.h: $(CARD_DIR)/%.cl | build
	(echo 'static const char kKernelSource[] = R"CLSRC('; cat $<; echo ')CLSRC";') > $@
$(ON_CARD:%=build/%_opencl.o): build/%_opencl.o: %_opencl.cpp build/%_cl.h $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Ibuild -c $< -o $@

# MC-Measure, a git submodule: the second opinion on the largest finds. Two of its constants become smaller: the threads, as the search
# needs them, and the largest patch, 320 million blocks^2, because it loads up to that much in advance around a river.
MC-Measure/measure.c:
	git submodule update --init MC-Measure
bin/mcmeasure: MC-Measure/measure.c build/flags | bin
	sed -E 's/^(#define THREADS) .*/\1 2/; s/^(#define MAX_CELLS) .*/\1 20000000LL/' $< > build/mcmeasure.c
	$(CC) $(FLAGS) -fwrapv -w -IMC-Measure/lib build/mcmeasure.c \
	    $(patsubst %,MC-Measure/lib/%.c,generator layers biomenoise biomes noise terrainnoise) -lm -pthread -o $@

bin/validate: core/tests/validate.cpp $(RULE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< $(RULE) -o $@
bin/test_pool: core/tests/pool.cpp $(addprefix build/,network.o system.o measurer.o confirmer.o) $(RULE) $(GATE) $(HEADERS) | bin $(CONFIRM)
	$(CXX) $(CXXFLAGS) $< $(filter %.o,$^) $(if $(WINDOWS),-lws2_32) -o $@
bin/compare_gpu: core/tests/compare_$(firstword $(ON_CARD)).cpp build/system.o $(CORE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/system.o $(CORE) $(LIBS) -o $@
ifeq ($(STYLE),places)
bin/compare_gate: core/tests/compare_gate.cpp build/system.o $(CORE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/system.o $(CORE) $(LIBS) -o $@
bin/rule_table: core/tests/$(word 1,$(RULE_TESTS)).cpp $(RULE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< $(RULE) -o $@
bin/test_tiles: core/tests/$(word 2,$(RULE_TESTS)).cpp core/tests/shape_tiles.hpp $(RULE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< $(RULE) -o $@
bin/test_calibration: core/tests/calibration.cpp build/system.o $(GATE) $(addprefix build/,calibration.o tables.o rule.o) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< $(filter %.o,$^) -o $@
bin/test_band: core/tests/band_finder.cpp core/tests/known_patch.hpp build/system.o $(SEARCHER) $(CORE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/system.o $(SEARCHER) $(CORE) $(LIBS) -o $@
bin/test_means: core/tests/octave_means.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< -o $@
# These measure the limits and the place scan, which a biome with a kNoise does not have.
ifeq ($(PAIR),)
bin/measure_cuts: core/tools/measure_cuts.cpp build/system.o $(SEARCHER) $(CORE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/system.o $(SEARCHER) $(CORE) $(LIBS) -o $@
bin/measure_limits: core/tools/measure_limits.cpp build/system.o $(GATE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/system.o $(GATE) -o $@
bin/rank_place: core/tools/rank_place.cpp core/tests/known_patch.hpp build/system.o $(SEARCHER) $(CORE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/system.o $(SEARCHER) $(CORE) $(LIBS) -o $@
endif
else
bin/test_tiles: core/tests/zone_tiles.cpp core/tests/shape_tiles.hpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< -o $@
bin/test_scan: core/tests/zone_scan.cpp build/world_scan.o $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/world_scan.o -o $@
bin/test_shares: core/tests/zone_shares.cpp build/zones.o build/world_scan.o $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/zones.o build/world_scan.o -o $@
bin/measure_share: core/tools/measure_share.cpp build/system.o $(GATE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< build/system.o $(GATE) -o $@
endif
bin/test_gate: core/tests/gate_places.cpp $(GATE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< $(GATE) -o $@
bin/flood: core/tools/flood.cpp $(RULE) $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< $(RULE) -o $@

# Independent checks: use make -j check.
CHECKS := check-worldgen check-tiles check-pool check-flood check-options check-search check-gpu
ifeq ($(STYLE),places)
CHECKS += check-rule $(if $(PAIR),,check-calibration check-means) $(if $(BAND),check-band) $(if $(CARD_GATE),check-gate)
endif
CHECKS += $(if $(filter zones,$(STYLE)),check-scan check-shares) $(if $(PAIR),$(if $(wildcard tests/gate_places.csv),check-gate-places))
.PHONY: $(CHECKS)
check: $(CHECKS)
check-worldgen: bin/validate                          # against what the game itself says
	bin/validate tests/reference.csv
check-scan: bin/test_scan                               # the world scan's tables against plain sums
	bin/test_scan $(firstword $(PLACE))
check-shares: bin/test_shares                           # the shares of a zone's points against plain code
	bin/test_shares tests/known_finds.csv
check-rule: bin/rule_table                            # the climates that count as the biome, against the biome tree
	bin/rule_table
check-tiles: bin/test_tiles                            # the fills on tiles against the plain ones
	bin/test_tiles
check-calibration: bin/test_calibration                   # its end when hardly any world passes, or at a stop signal
	bin/test_calibration
check-means: bin/test_means                             # a world score's window means against plain sums
	bin/test_means
check-band: bin/test_band                              # the places found without a card lead to the known patches
	bin/test_band tests/known_finds.csv
check-pool: bin/test_pool
	bin/test_pool $(PLACE) $(SIZE)
check-flood: bin/flood                                # the known size with the plain fill
	test "$$(bin/flood $(PLACE) | tr -d '\r')" = "$(SIZE) blocks^2"
check-options: bin/$(PROGRAM)-search
	core/tests/options.sh bin/$(PROGRAM)-search $(if $(PAIR),pair,places)
check-gate-places: bin/test_gate                      # the gate lets known large places through
	bin/test_gate tests/gate_places.csv
check-gpu: bin/compare_gpu                            # graphics cards against the processor
	bin/compare_gpu
check-gate: bin/compare_gate                          # the same for the gate
	bin/compare_gate
check-search: bin/$(PROGRAM)-search                       # the whole search must find known places
	rm -f build/check.*.csv
	bin/$(PROGRAM)-search seeds=tests/known_finds.csv out=build/check
	tail -n +2 build/check.finds.csv | cut -d, -f1,4 | LC_ALL=C sort > build/check.sizes    # any point inside a place will do
	grep '^[-0-9]' tests/known_finds.csv | cut -d, -f1,4 | LC_ALL=C sort | diff build/check.sizes -    # the list may have a header

# Writes core/worldgen_data.hpp anew from the game: make data SERVER_JAR=server.jar (Minecraft Java, from Mojang)
data: | build
	@test -f "$(SERVER_JAR)" || { echo 'usage: make data SERVER_JAR=/path/to/server.jar' >&2; exit 1; }
	python3 core/tools/worldgen_data.py $(SERVER_JAR) > build/worldgen_data.hpp
	mv build/worldgen_data.hpp core/worldgen_data.hpp

# Writes tests/reference.csv anew from the game: make reference SERVER_JAR=server.jar
reference: | build
	@test -f "$(SERVER_JAR)" || { echo 'usage: make reference SERVER_JAR=/path/to/server.jar' >&2; exit 1; }
	mkdir -p build/game
	cd build/game && java -DbundlerMainClass=net.minecraft.data.Main -jar $(abspath $(SERVER_JAR)) --help > /dev/null
	cd build/game && java -cp "$$(find . -name '*.jar' | tr '\n' :)" ../../core/tools/reference/Reference.java \
	    ../../core/tools/biome_ids.txt ../..

clean:
	rm -rf bin build
