#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <sycl/sycl.hpp>

// 2D block size
#define BSIZE 16
// Tile size in the x direction
#define XTILE 20

typedef double Real;

static void stencil3d(
    const Real*__restrict__ d_psi,
          Real*__restrict__ d_npsi,
    const Real*__restrict__ d_sigmaX,
    const Real*__restrict__ d_sigmaY,
    const Real*__restrict__ d_sigmaZ,
    int nx, int ny, int nz,
    const sycl::nd_item<3> &item,
    const sycl::local_accessor<Real, 3> &sm_psi)
{
  #define V0(y,z) sm_psi[pii][y][z]
  #define V1(y,z) sm_psi[cii][y][z]
  #define V2(y,z) sm_psi[nii][y][z]

  #define sigmaX(x,y,z,dir) d_sigmaX[ z + nz * ( y + ny * ( x + nx * dir ) ) ]
  #define sigmaY(x,y,z,dir) d_sigmaY[ z + nz * ( y + ny * ( x + nx * dir ) ) ]
  #define sigmaZ(x,y,z,dir) d_sigmaZ[ z + nz * ( y + ny * ( x + nx * dir ) ) ]

  #define psi(x,y,z) d_psi[ z + nz * ( (y) + ny * (x) ) ]
  #define npsi(x,y,z) d_npsi[ z + nz * ( (y) + ny * (x) ) ]

  // CUDA threadIdx.x/y -> SYCL local id 2/1; blockIdx.x/y/z -> group 2/1/0
  const int tjj = item.get_local_id(1);
  const int tkk = item.get_local_id(2);
  const int bx = item.get_group(2);
  const int by = item.get_group(1);
  const int bz = item.get_group(0);
  const int gx = item.get_group_range(2);
  const int gy = item.get_group_range(1);
  const int gz = item.get_group_range(0);

  // shift for each tile by updating device pointers
  d_psi = &(psi(XTILE*bx, (BSIZE-2)*by, (BSIZE-2)*bz));
  d_npsi = &(npsi(XTILE*bx, (BSIZE-2)*by, (BSIZE-2)*bz));

  d_sigmaX = &(sigmaX(XTILE*bx, (BSIZE-2)*by, (BSIZE-2)*bz, 0));
  d_sigmaY = &(sigmaY(XTILE*bx, (BSIZE-2)*by, (BSIZE-2)*bz, 0));
  d_sigmaZ = &(sigmaZ(XTILE*bx, (BSIZE-2)*by, (BSIZE-2)*bz, 0));

  int nLast_x=XTILE+1; int nLast_y=(BSIZE-1); int nLast_z=(BSIZE-1);
  if (bx == gx-1) nLast_x = nx-2 - XTILE * bx + 1;
  if (by == gy-1) nLast_y = ny-2 - (BSIZE-2) * by + 1;
  if (bz == gz-1) nLast_z = nz-2 - (BSIZE-2) * bz + 1;

  // The CUDA kernel returns early here. In SYCL every work-item of the
  // group must reach each barrier, so inactive work-items stay alive and
  // only participate in the barriers.
  const bool active = !(tjj>nLast_y || tkk>nLast_z);

  // previous, current, next, and temp indices
  int pii,cii,nii,tii;
  pii=0; cii=1; nii=2;

  Real xcharge,ycharge,zcharge,dV = 0;
  if (active) {
    sm_psi[cii][tjj][tkk] = psi(0,tjj,tkk);
    sm_psi[nii][tjj][tkk] = psi(1,tjj,tkk);
  }

  sycl::group_barrier(item.get_group());

  //initial
  if (active && (tkk>0) && (tkk<nLast_z) && (tjj>0) && (tjj<nLast_y))
  {
    Real xd=-V1(tjj,tkk) + V2(tjj,tkk);
    Real yd=(-V1(-1 + tjj,tkk) + V1(1 + tjj,tkk) - V2(-1 + tjj,tkk) + V2(1 + tjj,tkk))/4.;
    Real zd=(-V1(tjj,-1 + tkk) + V1(tjj,1 + tkk) - V2(tjj,-1 + tkk) + V2(tjj,1 + tkk))/4.;
    dV -= sigmaX(1,tjj,tkk,0) * xd + sigmaX(1,tjj,tkk,1) * yd + sigmaX(1,tjj,tkk,2) * zd ;
  }

  tii=pii; pii=cii; cii=nii; nii=tii;

  for(int ii=1;ii<nLast_x;ii++)
  {
    if (active) sm_psi[nii][tjj][tkk] = psi(ii+1,tjj,tkk);
    sycl::group_barrier(item.get_group());

    // y face current
    if (active && (tkk>0) && (tkk<nLast_z) && (tjj<nLast_y))
    {
      Real xd=(-V0(tjj,tkk) - V0(1 + tjj,tkk) + V2(tjj,tkk) + V2(1 + tjj,tkk))/4.;
      Real yd=-V1(tjj,tkk) + V1(1 + tjj,tkk);
      Real zd=(-V1(tjj,-1 + tkk) + V1(tjj,1 + tkk) - V1(1 + tjj,-1 + tkk) + V1(1 + tjj,1 + tkk))/4.;
      ycharge = sigmaY(ii,tjj+1,tkk,0) * xd + sigmaY(ii,tjj+1,tkk,1) * yd + sigmaY(ii,tjj+1,tkk,2) * zd ;
      dV += ycharge;
      sm_psi[3][tjj][tkk]=ycharge;
    }
    sycl::group_barrier(item.get_group());

    if (active && (tkk>0) && (tkk<nLast_z) && (tjj>0) && (tjj<nLast_y))
      dV -= sm_psi[3][tjj-1][tkk];  //bring from left

    sycl::group_barrier(item.get_group());

    // z face current
    if (active && (tkk<nLast_z) && (tjj>0) && (tjj<nLast_y))
    {
      Real xd=(-V0(tjj,tkk) - V0(tjj,1 + tkk) + V2(tjj,tkk) + V2(tjj,1 + tkk))/4.;
      Real yd=(-V1(-1 + tjj,tkk) - V1(-1 + tjj,1 + tkk) + V1(1 + tjj,tkk) + V1(1 + tjj,1 + tkk))/4.;
      Real zd=-V1(tjj,tkk) + V1(tjj,1 + tkk);
      zcharge = sigmaZ(ii,tjj,tkk+1,0) * xd + sigmaZ(ii,tjj,tkk+1,1) * yd + sigmaZ(ii,tjj,tkk+1,2) * zd ;
      dV += zcharge;
      sm_psi[3][tjj][tkk]=zcharge;
    }

    sycl::group_barrier(item.get_group());

    if (active && (tkk>0) && (tkk<nLast_z) && (tjj>0) && (tjj<nLast_y))
      dV -= sm_psi[3][tjj][tkk-1];
    sycl::group_barrier(item.get_group());

    // x face current
    if (active && (tkk>0) && (tkk<nLast_z) && (tjj>0) && (tjj<nLast_y))
    {
      Real xd=-V1(tjj,tkk) + V2(tjj,tkk);
      Real yd=(-V1(-1 + tjj,tkk) + V1(1 + tjj,tkk) - V2(-1 + tjj,tkk) + V2(1 + tjj,tkk))/4.;
      Real zd=(-V1(tjj,-1 + tkk) + V1(tjj,1 + tkk) - V2(tjj,-1 + tkk) + V2(tjj,1 + tkk))/4.;
      xcharge = sigmaX(ii+1,tjj,tkk,0) * xd + sigmaX(ii+1,tjj,tkk,1) * yd + sigmaX(ii+1,tjj,tkk,2) * zd ;
      dV += xcharge;
      npsi(ii,tjj,tkk) = dV; //store dV
      dV = -xcharge; //pass to the next cell in x-dir
    }
    sycl::group_barrier(item.get_group());
    tii=pii; pii=cii; cii=nii; nii=tii;
  }

  #undef V0
  #undef V1
  #undef V2
  #undef sigmaX
  #undef sigmaY
  #undef sigmaZ
  #undef psi
  #undef npsi
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <grid dimension> <repeat>\n", argv[0]);
    return 1;
  }
  const int size = atoi(argv[1]);
  const int repeat = atoi(argv[2]);
  const int nx = size;
  const int ny = size;
  const int nz = size;
  const int vol = nx * ny * nz;
  printf("Grid dimension: nx=%d ny=%d nz=%d\n",nx,ny,nz);

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};

  Real *d_Vm, *d_dVm, *d_sigma;

  // allocate and initialize Vm
  d_Vm = sycl::malloc_device<Real>(vol, q);
  Real *h_Vm = (Real*) malloc (sizeof(Real)*vol);

#define h_Vm(x,y,z) h_Vm[ z + nz * ( y + ny * ( x  ) ) ]

  for(int ii=0;ii<nx;ii++)
    for(int jj=0;jj<ny;jj++)
      for(int kk=0;kk<nz;kk++)
        h_Vm(ii,jj,kk) = (ii*(ny*nz) + jj * nz + kk) % 19;

  q.memcpy(d_Vm, h_Vm, sizeof(Real) * vol).wait();

  // allocate and initialize sigma
  d_sigma = sycl::malloc_device<Real>((size_t)vol*9, q);
  Real *h_sigma = (Real*) malloc(sizeof(Real)*vol*9);

  for (int i = 0; i < vol*9; i++) h_sigma[i] = i % 19;

  q.memcpy(d_sigma, h_sigma, sizeof(Real) * vol*9).wait();

  // reset dVm
  d_dVm = sycl::malloc_device<Real>(vol, q);
  q.memset(d_dVm, 0, sizeof(Real) * vol).wait();

  //determine block sizes
  int bdimz = (nz-2)/(BSIZE-2) + ((nz-2)%(BSIZE-2)==0?0:1);
  int bdimy = (ny-2)/(BSIZE-2) + ((ny-2)%(BSIZE-2)==0?0:1);
  int bdimx = (nx-2)/XTILE + ((nx-2)%XTILE==0?0:1);

  // CUDA: grids (bdimx, bdimy, bdimz), blocks (BSIZE, BSIZE, 1).
  // SYCL dimension 2 is the fastest (CUDA x).
  sycl::range<3> lws (1, BSIZE, BSIZE);
  sycl::range<3> gws ((size_t)bdimz * 1, (size_t)bdimy * BSIZE, (size_t)bdimx * BSIZE);

  const Real *sX = d_sigma;
  const Real *sY = d_sigma + 3*vol;
  const Real *sZ = d_sigma + 6*vol;
  const Real *Vm = d_Vm;
  Real *dVm = d_dVm;

  q.wait();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    q.submit([&](sycl::handler &cgh) {
      sycl::local_accessor<Real, 3> sm_psi(sycl::range<3>(4, BSIZE, BSIZE), cgh);
      cgh.parallel_for(sycl::nd_range<3>(gws, lws), [=](sycl::nd_item<3> item) {
        stencil3d(Vm, dVm, sX, sY, sZ, nx, ny, nz, item, sm_psi);
      });
    });
  }

  q.wait();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  // read dVm
  Real *h_dVm = (Real*) malloc (sizeof(Real) * vol);
  q.memcpy(h_dVm, d_dVm, vol*sizeof(Real)).wait();

#ifdef DUMP
  for(int ii=0;ii<nx;ii++)
    for(int jj=0;jj<ny;jj++)
      for(int kk=0;kk<nz;kk++)
        printf("dVm (%d,%d,%d)=%e\n",ii,jj,kk,h_dVm[kk+nz*(jj+ny*ii)]);
#endif

  sycl::free(d_Vm, q);
  sycl::free(d_dVm, q);
  sycl::free(d_sigma, q);
  free(h_sigma);
  free(h_Vm);
  free(h_dVm);

  return 0;
}
