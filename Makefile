CXX := g++
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra

.PHONY: all build bench edge package clean

all: build

build: build/Solution build/judge build/baseline

build/Solution: Solution.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) Solution.cpp -o build/Solution

build/judge: tools/judge.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) tools/judge.cpp -o build/judge

build/baseline: tools/baseline.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) tools/baseline.cpp -o build/baseline

tests/bench:
	python3 tools/gen_tests.py

bench: build tests/bench
	python3 -u tools/run_bench.py build/Solution

edge: build
	python3 -u tools/stress_edge.py

# Package submission strictly per competition rules:
# zip archive containing Solution.cpp directly at root with no extra directories
package: Solution.cpp
	rm -f Solution.zip
	zip -j -9 Solution.zip Solution.cpp
	unzip -l Solution.zip

clean:
	rm -rf build tests/bench tests/edge Solution.zip
