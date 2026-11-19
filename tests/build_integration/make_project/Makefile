# Makefile build: nvcc for .cu (relocatable device code), $(CXX) for the host
# C++ file, $(CC) for the C file, nvcc links.
#   make                                     (CUDA)
#   make NVCC=cu2sycl-cc CXX=cu2sycl-cxx     (SYCL)
NVCC ?= nvcc
CUDA_PATH ?= /usr/local/cuda
NVCCFLAGS ?= -O2 -std=c++17 -arch=sm_89 -rdc=true --expt-relaxed-constexpr -Xcompiler -fPIC,-Wall
CXXFLAGS ?= -O2 -std=c++17
CFLAGS ?= -O2

app: scale.o reduce.o main.o checksum.o
	$(NVCC) $(NVCCFLAGS) -o $@ $^ -lcublas

%.o: %.cu kern.cuh
	$(NVCC) $(NVCCFLAGS) -dc $< -o $@

main.o: main.cpp kern.cuh checksum.h
	$(CXX) $(CXXFLAGS) -I$(CUDA_PATH)/include -c $< -o $@

checksum.o: checksum.c checksum.h
	$(CC) $(CFLAGS) -c $< -o $@

test: app
	./app

clean:
	rm -f app *.o

.PHONY: test clean
