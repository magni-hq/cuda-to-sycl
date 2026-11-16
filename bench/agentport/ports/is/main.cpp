#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cmath>
#include <chrono>
#include <sycl/sycl.hpp>
#include "is.h"
#include "kernels.h"

/**********************/
/* partial verif info */
/**********************/
int test_index_array[TEST_ARRAY_SIZE],
    test_rank_array[TEST_ARRAY_SIZE],

    S_test_index_array[TEST_ARRAY_SIZE] = {48427,17148,23627,62548,4431},
    S_test_rank_array[TEST_ARRAY_SIZE] = {0,18,346,64917,65463},

    W_test_index_array[TEST_ARRAY_SIZE] = {357773,934767,875723,898999,404505},
    W_test_rank_array[TEST_ARRAY_SIZE] = {1249,11698,1039987,1043896,1048018},

    A_test_index_array[TEST_ARRAY_SIZE] = {2112377,662041,5336171,3642833,4250760},
    A_test_rank_array[TEST_ARRAY_SIZE] = {104,17523,123928,8288932,8388264},

    B_test_index_array[TEST_ARRAY_SIZE] = {41869,812306,5102857,18232239,26860214},
    B_test_rank_array[TEST_ARRAY_SIZE] = {33422937,10244,59149,33135281,99}, 

    C_test_index_array[TEST_ARRAY_SIZE] = {44172927,72999161,74326391,129606274,21736814},
    C_test_rank_array[TEST_ARRAY_SIZE] = {61147,882988,266290,133997595,133525895},

    D_test_index_array[TEST_ARRAY_SIZE] = {1317351170,995930646,1157283250,1503301535,1453734525},
    D_test_rank_array[TEST_ARRAY_SIZE] = {1,36538729,1978098519,2145192618,2147425337};

/* is */
int main(int argc, char** argv){
  /* printout initial NPB info */
  printf("\n\n NAS Parallel Benchmarks 4.1 IS Benchmark\n\n");
  printf(" Size:  %ld  (class %c)\n", (long)TOTAL_KEYS, CLASS);
  printf(" Iterations:   %d\n", MAX_ITERATIONS);

  if (argc != 4) {
    printf("Usage: %s <threads per block for the create_seq kernel>\n", argv[0]);
    printf("           <threads per block for the rank kernel>\n");
    printf("           <threads per block for the verify kernel>\n");
    return 1;
  }

  int i, iteration;
  int passed_verification;
  int* key_array_device; 
  int* key_buff1_device; 
  int* key_buff2_device;
  int* index_array_device; 
  int* rank_array_device;
  int* partial_verify_vals_device;
  int* passed_verification_device;
  int* sum_device;
  size_t size_key_array_device; 
  size_t size_key_buff1_device; 
  size_t size_key_buff2_device;
  size_t size_index_array_device; 
  size_t size_rank_array_device;
  size_t size_partial_verify_vals_device;
  size_t size_passed_verification_device;
  size_t size_sum_device;
  int size_shared_data_on_rank_4;
  int size_shared_data_on_rank_5;
  int size_shared_data_on_full_verify_3;
  int threads_per_block_on_create_seq;
  int threads_per_block_on_rank;
  int threads_per_block_on_rank_1;
  int threads_per_block_on_rank_2;
  int threads_per_block_on_rank_3;
  int threads_per_block_on_rank_4;
  int threads_per_block_on_rank_5;
  int threads_per_block_on_rank_6;
  int threads_per_block_on_rank_7;
  int threads_per_block_on_full_verify;
  int threads_per_block_on_full_verify_1;
  int threads_per_block_on_full_verify_2;
  int threads_per_block_on_full_verify_3;
  int blocks_per_grid_on_create_seq;
  int blocks_per_grid_on_rank_1;
  int blocks_per_grid_on_rank_2;
  int blocks_per_grid_on_rank_3;
  int blocks_per_grid_on_rank_4;
  int blocks_per_grid_on_rank_5;
  int blocks_per_grid_on_rank_6;
  int blocks_per_grid_on_rank_7;
  int blocks_per_grid_on_full_verify_1;
  int blocks_per_grid_on_full_verify_2;
  int blocks_per_grid_on_full_verify_3;
  int amount_of_work_on_create_seq;
  int amount_of_work_on_rank_1;
  int amount_of_work_on_rank_2;
  int amount_of_work_on_rank_3;
  int amount_of_work_on_rank_4;
  int amount_of_work_on_rank_5;
  int amount_of_work_on_rank_6;
  int amount_of_work_on_rank_7;
  int amount_of_work_on_full_verify_1;
  int amount_of_work_on_full_verify_2;
  int amount_of_work_on_full_verify_3;

  /* define threads_per_block */
  threads_per_block_on_create_seq = atoi(argv[1]);
  threads_per_block_on_rank = atoi(argv[2]);
  threads_per_block_on_full_verify = atoi(argv[3]);

  /* initialize the verification arrays for a valid class */
  for(i=0; i<TEST_ARRAY_SIZE; i++){
    switch(CLASS){
      case 'S':
        test_index_array[i] = S_test_index_array[i];
        test_rank_array[i]  = S_test_rank_array[i];
        break;
      case 'A':
        test_index_array[i] = A_test_index_array[i];
        test_rank_array[i]  = A_test_rank_array[i];
        break;
      case 'W':
        test_index_array[i] = W_test_index_array[i];
        test_rank_array[i]  = W_test_rank_array[i];
        break;
      case 'B':
        test_index_array[i] = B_test_index_array[i];
        test_rank_array[i]  = B_test_rank_array[i];
        break;
      case 'C':
        test_index_array[i] = C_test_index_array[i];
        test_rank_array[i]  = C_test_rank_array[i];
        break;
      case 'D':
        test_index_array[i] = D_test_index_array[i];
        test_rank_array[i]  = D_test_rank_array[i];
        break;
    };
  }

  threads_per_block_on_rank_1=1;
  threads_per_block_on_rank_2=threads_per_block_on_rank;
  threads_per_block_on_rank_3=threads_per_block_on_rank;
  threads_per_block_on_rank_4=threads_per_block_on_rank;
  threads_per_block_on_rank_5=threads_per_block_on_rank;
  threads_per_block_on_rank_6=threads_per_block_on_rank;
  threads_per_block_on_rank_7=1;
  threads_per_block_on_full_verify_1=threads_per_block_on_full_verify;
  threads_per_block_on_full_verify_2=threads_per_block_on_full_verify;
  threads_per_block_on_full_verify_3=threads_per_block_on_full_verify;

  amount_of_work_on_create_seq=threads_per_block_on_create_seq*threads_per_block_on_create_seq;
  amount_of_work_on_rank_1=1;
  amount_of_work_on_rank_2=MAX_KEY;
  amount_of_work_on_rank_3=NUM_KEYS;
  amount_of_work_on_rank_4=threads_per_block_on_rank_4*threads_per_block_on_rank_4;
  amount_of_work_on_rank_5=threads_per_block_on_rank_5;
  amount_of_work_on_rank_6=threads_per_block_on_rank_6*threads_per_block_on_rank_6;
  amount_of_work_on_rank_7=1;
  amount_of_work_on_full_verify_1=NUM_KEYS;
  amount_of_work_on_full_verify_2=NUM_KEYS;
  amount_of_work_on_full_verify_3=NUM_KEYS;

  blocks_per_grid_on_create_seq=(ceil((double)(amount_of_work_on_create_seq)/(double)(threads_per_block_on_create_seq)));

  blocks_per_grid_on_rank_1=1;

  blocks_per_grid_on_rank_2=(ceil((double)(amount_of_work_on_rank_2)/(double)(threads_per_block_on_rank_2)));

  blocks_per_grid_on_rank_3=(ceil((double)(amount_of_work_on_rank_3)/(double)(threads_per_block_on_rank_3)));

  if(amount_of_work_on_rank_4 > MAX_KEY){amount_of_work_on_rank_4=MAX_KEY;}
  blocks_per_grid_on_rank_4=(ceil((double)(amount_of_work_on_rank_4)/(double)(threads_per_block_on_rank_4)));

  blocks_per_grid_on_rank_5=1;

  if(amount_of_work_on_rank_6 > MAX_KEY){amount_of_work_on_rank_6=MAX_KEY;}
  blocks_per_grid_on_rank_6=(ceil((double)(amount_of_work_on_rank_6)/(double)(threads_per_block_on_rank_6)));

  blocks_per_grid_on_rank_7=1;

  blocks_per_grid_on_full_verify_1=(ceil((double)(amount_of_work_on_full_verify_1)/(double)(threads_per_block_on_full_verify_1)));
  blocks_per_grid_on_full_verify_2=(ceil((double)(amount_of_work_on_full_verify_2)/(double)(threads_per_block_on_full_verify_2)));
  blocks_per_grid_on_full_verify_3=(ceil((double)(amount_of_work_on_full_verify_3)/(double)(threads_per_block_on_full_verify_3)));

  size_key_array_device=SIZE_OF_BUFFERS*sizeof(int); 
  size_key_buff1_device=MAX_KEY*sizeof(int); 
  size_key_buff2_device=SIZE_OF_BUFFERS*sizeof(int);
  size_index_array_device=TEST_ARRAY_SIZE*sizeof(int); 
  size_rank_array_device=TEST_ARRAY_SIZE*sizeof(int);
  size_partial_verify_vals_device=TEST_ARRAY_SIZE*sizeof(int);
  size_passed_verification_device=1*sizeof(int);
  size_sum_device=threads_per_block_on_rank*sizeof(int);
  size_shared_data_on_rank_4=2*threads_per_block_on_rank_4*sizeof(int);
  size_shared_data_on_rank_5=2*threads_per_block_on_rank_5*sizeof(int);
  size_shared_data_on_full_verify_3=threads_per_block_on_full_verify_3*sizeof(int);

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};

  key_array_device = sycl::malloc_device<int>(size_key_array_device / sizeof(int), q);
  key_buff1_device = sycl::malloc_device<int>(size_key_buff1_device / sizeof(int), q);
  key_buff2_device = sycl::malloc_device<int>(size_key_buff2_device / sizeof(int), q);
  index_array_device = sycl::malloc_device<int>(size_index_array_device / sizeof(int), q);
  rank_array_device = sycl::malloc_device<int>(size_rank_array_device / sizeof(int), q);
  partial_verify_vals_device = sycl::malloc_device<int>(size_partial_verify_vals_device / sizeof(int), q);
  passed_verification_device = sycl::malloc_device<int>(size_passed_verification_device / sizeof(int), q);
  sum_device = sycl::malloc_device<int>(size_sum_device / sizeof(int), q);

  q.memcpy(index_array_device, test_index_array, size_index_array_device).wait();
  q.memcpy(rank_array_device, test_rank_array, size_rank_array_device).wait();

  /* generate random number sequence and subsequent keys on all procs */
  {
    const int nb = blocks_per_grid_on_create_seq;
    const int aw = amount_of_work_on_create_seq;
    int* ka = key_array_device;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)blocks_per_grid_on_create_seq * threads_per_block_on_create_seq),
                          sycl::range<1>(threads_per_block_on_create_seq)),
        [=](sycl::nd_item<1> item) {
          create_seq_gpu_kernel(item, ka,
              314159265.00, /* random number gen seed */
              1220703125.00, /* random number gen mult */
              nb, aw);
        });
  }

  /* reset verification counter */
  passed_verification = 0;

  q.memcpy(passed_verification_device, &passed_verification,
           size_passed_verification_device).wait();

  q.wait();
  auto start = std::chrono::steady_clock::now();

  const sycl::nd_range<1> ndr_rank_2(
      sycl::range<1>((size_t)blocks_per_grid_on_rank_2 * threads_per_block_on_rank_2),
      sycl::range<1>(threads_per_block_on_rank_2));
  const sycl::nd_range<1> ndr_rank_3(
      sycl::range<1>((size_t)blocks_per_grid_on_rank_3 * threads_per_block_on_rank_3),
      sycl::range<1>(threads_per_block_on_rank_3));
  const sycl::nd_range<1> ndr_rank_4(
      sycl::range<1>((size_t)blocks_per_grid_on_rank_4 * threads_per_block_on_rank_4),
      sycl::range<1>(threads_per_block_on_rank_4));
  const sycl::nd_range<1> ndr_rank_5(
      sycl::range<1>((size_t)blocks_per_grid_on_rank_5 * threads_per_block_on_rank_5),
      sycl::range<1>(threads_per_block_on_rank_5));
  const sycl::nd_range<1> ndr_rank_6(
      sycl::range<1>((size_t)blocks_per_grid_on_rank_6 * threads_per_block_on_rank_6),
      sycl::range<1>(threads_per_block_on_rank_6));
  const size_t shared_elems_rank_4 = size_shared_data_on_rank_4 / sizeof(int);
  const size_t shared_elems_rank_5 = size_shared_data_on_rank_5 / sizeof(int);

  for(iteration=1; iteration<=MAX_ITERATIONS; iteration++){
    {
      int* ka = key_array_device;
      int* pvv = partial_verify_vals_device;
      const int* ia = index_array_device;
      const int it = iteration;
      const int nb = blocks_per_grid_on_rank_1;
      const int aw = amount_of_work_on_rank_1;
      q.single_task([=]() {
        rank_gpu_kernel_1(ka, pvv, ia, it, nb, aw);
      });
    }

    {
      int* kb1 = key_buff1_device;
      const int nb = blocks_per_grid_on_rank_2;
      const int aw = amount_of_work_on_rank_2;
      q.parallel_for(ndr_rank_2, [=](sycl::nd_item<1> item) {
        rank_gpu_kernel_2(item, kb1, nb, aw);
      });
    }

    {
      int* kb1 = key_buff1_device;
      const int* ka = key_array_device;
      const int nb = blocks_per_grid_on_rank_3;
      const int aw = amount_of_work_on_rank_3;
      q.parallel_for(ndr_rank_3, [=](sycl::nd_item<1> item) {
        rank_gpu_kernel_3(item, kb1, ka, nb, aw);
      });
    }

    {
      int* kb1 = key_buff1_device;
      int* sd = sum_device;
      const int nb = blocks_per_grid_on_rank_4;
      const int aw = amount_of_work_on_rank_4;
      q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> sm(sycl::range<1>(shared_elems_rank_4), h);
        h.parallel_for(ndr_rank_4, [=](sycl::nd_item<1> item) {
          rank_gpu_kernel_4(item, &sm[0], kb1, kb1, sd, nb, aw);
        });
      });
    }

    {
      int* sd = sum_device;
      const int nb = blocks_per_grid_on_rank_5;
      const int aw = amount_of_work_on_rank_5;
      q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> sm(sycl::range<1>(shared_elems_rank_5), h);
        h.parallel_for(ndr_rank_5, [=](sycl::nd_item<1> item) {
          rank_gpu_kernel_5(item, &sm[0], sd, sd, nb, aw);
        });
      });
    }

    {
      int* kb1 = key_buff1_device;
      const int* sd = sum_device;
      const int nb = blocks_per_grid_on_rank_6;
      const int aw = amount_of_work_on_rank_6;
      q.parallel_for(ndr_rank_6, [=](sycl::nd_item<1> item) {
        rank_gpu_kernel_6(item, kb1, kb1, sd, nb, aw);
      });
    }

    {
      const int* pvv = partial_verify_vals_device;
      const int* kb1 = key_buff1_device;
      const int* ra = rank_array_device;
      int* pvd = passed_verification_device;
      const int it = iteration;
      const int nb = blocks_per_grid_on_rank_7;
      const int aw = amount_of_work_on_rank_7;
      q.single_task([=]() {
        rank_gpu_kernel_7(pvv, kb1, ra, pvd, it, nb, aw);
      });
    }
  }

  q.wait();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of the rank kernels %f (s)\n",
         (time * 1e-9f) / MAX_ITERATIONS);

  q.memcpy(&passed_verification, passed_verification_device,
           size_passed_verification_device).wait();

  /*
   * this tests that keys are in sequence: sorting of last ranked key seq
   * occurs here, but is an untimed operation
   */
  int* memory_aux_device;
  int size_aux = amount_of_work_on_full_verify_3/threads_per_block_on_full_verify_3;
  int size_memory_aux=sizeof(int)*size_aux;
  memory_aux_device = sycl::malloc_device<int>(size_aux, q);

  /* full_verify_gpu_kernel_1 */
  {
    const int* ka = key_array_device;
    int* kb2 = key_buff2_device;
    const int nb = blocks_per_grid_on_full_verify_1;
    const int aw = amount_of_work_on_full_verify_1;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)blocks_per_grid_on_full_verify_1 * threads_per_block_on_full_verify_1),
                          sycl::range<1>(threads_per_block_on_full_verify_1)),
        [=](sycl::nd_item<1> item) {
          full_verify_gpu_kernel_1(item, ka, kb2, nb, aw);
        });
  }

  /* full_verify_gpu_kernel_2 */
  {
    const int* kb2 = key_buff2_device;
    int* kb1 = key_buff1_device;
    int* ka = key_array_device;
    const int nb = blocks_per_grid_on_full_verify_2;
    const int aw = amount_of_work_on_full_verify_2;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)blocks_per_grid_on_full_verify_2 * threads_per_block_on_full_verify_2),
                          sycl::range<1>(threads_per_block_on_full_verify_2)),
        [=](sycl::nd_item<1> item) {
          full_verify_gpu_kernel_2(item, kb2, kb1, ka, nb, aw);
        });
  }

  /* full_verify_gpu_kernel_3 */
  {
    const int* ka = key_array_device;
    int* aux = memory_aux_device;
    const int nb = blocks_per_grid_on_full_verify_3;
    const int aw = amount_of_work_on_full_verify_3;
    const size_t shared_elems = size_shared_data_on_full_verify_3 / sizeof(int);
    const sycl::nd_range<1> ndr(
        sycl::range<1>((size_t)blocks_per_grid_on_full_verify_3 * threads_per_block_on_full_verify_3),
        sycl::range<1>(threads_per_block_on_full_verify_3));
    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<int, 1> sm(sycl::range<1>(shared_elems), h);
      h.parallel_for(ndr, [=](sycl::nd_item<1> item) {
        full_verify_gpu_kernel_3(item, &sm[0], ka, aux, nb, aw);
      });
    });
  }

  /* reduce on cpu */
  int j = 0;
  int* memory_aux_host=(int*)malloc(size_memory_aux);
  q.memcpy(memory_aux_host, memory_aux_device, size_memory_aux).wait();
  for(i=0; i<size_aux; i++){
    j += memory_aux_host[i];
  }

  if(j!=0){
    printf( "Full_verify: number of keys out of sort: %ld\n", (long)j );
  }else{
    passed_verification++;
  }

  sycl::free(memory_aux_device, q);
  free(memory_aux_host);


  char gpu_config[256];
  char gpu_config_string[2048];
  sprintf(gpu_config, "%5s\t%25s\n", "GPU Kernel", "Threads Per Block");
  strcpy(gpu_config_string, gpu_config);
  sprintf(gpu_config, "%29s\t%25d\n", " create", threads_per_block_on_create_seq);
  strcat(gpu_config_string, gpu_config);
  sprintf(gpu_config, "%29s\t%25d\n", " rank", threads_per_block_on_rank);
  strcat(gpu_config_string, gpu_config);
  sprintf(gpu_config, "%29s\t%25d\n", " verify", threads_per_block_on_full_verify);
  strcat(gpu_config_string, gpu_config);

  /* the final printout  */
  if(passed_verification != 5*MAX_ITERATIONS+1) {passed_verification = 0;}
  printf("%s\n", passed_verification ? "PASS" : "FAIL");

  sycl::free(key_array_device, q);
  sycl::free(key_buff1_device, q);
  sycl::free(key_buff2_device, q);
  sycl::free(index_array_device, q);
  sycl::free(rank_array_device, q);
  sycl::free(partial_verify_vals_device, q);
  sycl::free(passed_verification_device, q);
  sycl::free(sum_device, q);

  return 0;
}

