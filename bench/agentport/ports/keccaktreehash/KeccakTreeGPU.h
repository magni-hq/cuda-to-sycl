/*
GPU Implementation of Keccak by Guillaume Sevestre, 2010

This code is hereby put in the public domain.
It is given as is, without any guarantee.
*/

#ifndef KECCAKTREEGPU_H_INCLUDED
#define KECCAKTREEGPU_H_INCLUDED

#include "KeccakTree.h"
#include "KeccakTypes.h"

#include <sycl/sycl.hpp>

//SYCL queue shared by all device code (in-order, default selector)
sycl::queue &getQueue();

//************************
//First Tree mode
//data to be hashed is in h_inBuffer
//output chaining values hashes are copied to h_outBuffer
//************************

void KeccakTreeGPU(tKeccakLane * h_inBuffer, tKeccakLane * d_inBuffer, 
                   tKeccakLane * h_outBuffer, tKeccakLane * d_outBuffer, 
                   tKeccakLane * d_KeccakF_RoundConstants);


//error function
void  checkCUDAError(const char *msg);

#endif // KECCAKTREEGPU_H_INCLUDED
