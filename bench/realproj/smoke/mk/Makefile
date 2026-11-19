NVCC ?= nvcc
CUDA_PATH ?= /usr/local/cuda
all: app
kern.o: kern.cu kern.cuh
	$(NVCC) -O3 -std=c++14 -arch=sm_89 --expt-relaxed-constexpr -Xcompiler -fPIC -c kern.cu -o kern.o
main.o: main.cpp kern.cuh
	g++ -O2 -I$(CUDA_PATH)/include -c main.cpp -o main.o
app: kern.o main.o
	$(NVCC) -o app kern.o main.o -lcublas
test: app
	./app 1000 && ./app 50000 && echo ALL_OK
