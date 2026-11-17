/******************************************************************************
 * Copyright (c) 2011-2018, NVIDIA CORPORATION.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/



    // First-pass histogram kernel (binning into privatized counters)
    template <
        int         NUM_PARTS,
        int         ACTIVE_CHANNELS,
        int         NUM_BINS,
        typename    PixelType>
    inline void histogram_smem_atomics(
        const PixelType *in,
        int width,
        int height,
        unsigned int *out,
        unsigned int *smem,
        const sycl::nd_item<2> &item)
    {
        // CUDA x dimension maps to SYCL dimension 1, y to dimension 0
        const int lx = item.get_local_id(1), ly = item.get_local_id(0);
        const int bx = item.get_group(1),    by = item.get_group(0);
        const int bdx = item.get_local_range(1), bdy = item.get_local_range(0);
        const int gdx = item.get_group_range(1), gdy = item.get_group_range(0);

        // global position and size
        int x = bx * bdx + lx;
        int y = by * bdy + ly;
        int nx = bdx * gdx;
        int ny = bdy * gdy;

        // threads in workgroup
        int t = lx + ly * bdx; // thread index in workgroup, linear in 0..nt-1
        int nt = bdx * bdy; // total threads in workgroup

        // group index in 0..ngroups-1
        int g = bx + by * gdx;

        // initialize smem
        for (int i = t; i < ACTIVE_CHANNELS * NUM_BINS + 3; i += nt)
            smem[i] = 0;
        sycl::group_barrier(item.get_group());

        // process pixels
        // updates our group's partial histogram in smem
        for (int col = x; col < width; col += nx)
        {
            for (int row = y; row < height; row += ny)
            {
                PixelType pixel = in[row * width + col];

                unsigned int bins[ACTIVE_CHANNELS];
                DecodePixel<NUM_BINS>(pixel, bins);

                #pragma unroll
                for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
                {
                    sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        ref(smem[(NUM_BINS * CHANNEL) + bins[CHANNEL] + CHANNEL]);
                    ref.fetch_add(1u);
                }
            }
        }

        sycl::group_barrier(item.get_group());

        // move to our workgroup's slice of output
        out += g * NUM_PARTS;

        // store local output to global
        for (int i = t; i < NUM_BINS; i += nt)
        {
            #pragma unroll
            for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
                out[i + NUM_BINS * CHANNEL] = smem[i + NUM_BINS * CHANNEL + CHANNEL];
        }
    }

    // Second pass histogram kernel (accumulation)
    template <
        int         NUM_PARTS,
        int         ACTIVE_CHANNELS,
        int         NUM_BINS>
    inline void histogram_smem_accum(
        const unsigned int *in,
        int n,
        unsigned int *out,
        const sycl::nd_item<1> &item)
    {
        int i = item.get_global_id(0);
        if (i > ACTIVE_CHANNELS * NUM_BINS) return; // out of range
        unsigned int total = 0;
        for (int j = 0; j < n; j++)
            total += in[i + NUM_PARTS * j];
        out[i] = total;
    }



template <
    int         ACTIVE_CHANNELS,
    int         NUM_BINS,
    typename    PixelType>
double run_smem_atomics(
    PixelType *d_image,
    int width,
    int height,
    unsigned int *d_hist, 
    bool warmup)
{
    enum
    {
        NUM_PARTS = 1024
    };

    sycl::queue &q = GetQueue();

    // dim3 block(32, 4); dim3 grid(16, 16);  (x -> SYCL dim 1, y -> SYCL dim 0)
    const sycl::range<2> block(4, 32);
    const sycl::range<2> grid(16, 16);
    int total_blocks = grid[0] * grid[1];

    // allocate partial histogram
    unsigned int *d_part_hist = sycl::malloc_device<unsigned int>(total_blocks * NUM_PARTS, q);

    const int block2 = 128;
    const int grid2 = (ACTIVE_CHANNELS * NUM_BINS + block2 - 1) / block2;

    GpuTimer gpu_timer;

    sycl::event e1 = q.submit([&](sycl::handler &h) {
        sycl::local_accessor<unsigned int, 1> smem(sycl::range<1>(ACTIVE_CHANNELS * NUM_BINS + 3), h);
        h.parallel_for(sycl::nd_range<2>(grid * block, block), [=](sycl::nd_item<2> item) {
            histogram_smem_atomics<NUM_PARTS, ACTIVE_CHANNELS, NUM_BINS>(
                d_image,
                width,
                height,
                d_part_hist,
                smem.template get_multi_ptr<sycl::access::decorated::no>().get(),
                item);
        });
    });
    gpu_timer.Start(e1);

    sycl::event e2 = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(grid2 * block2), sycl::range<1>(block2)),
        [=](sycl::nd_item<1> item) {
            histogram_smem_accum<NUM_PARTS, ACTIVE_CHANNELS, NUM_BINS>(
                d_part_hist,
                total_blocks,
                d_hist,
                item);
        });
    gpu_timer.Stop(e2);

    float elapsed_millis = gpu_timer.ElapsedMillis();

    sycl::free(d_part_hist, q);

    return elapsed_millis;
}

