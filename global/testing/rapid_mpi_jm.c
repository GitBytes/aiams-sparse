#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>
#include <mpi.h>

/*#include "macdecls.h"
#include "ga.h"
#include "mp3.h"
*/

#include <rapid.h>

//#define NDIM 8388608
//#define NDIM (1ULL << 10ULL ) // 1kib 
//#define NDIM (1ULL << 11ULL ) // 2kib 
//#define NDIM (1ULL << 12ULL ) // 4kib 
//#define NDIM (1ULL << 13ULL ) // 8kib 
//#define NDIM (1ULL << 14ULL ) // 16kib 
//#define NDIM (1ULL << 15ULL ) // 32kib 
//#define NDIM (1ULL << 16ULL ) // 64kib 
//#define NDIM (1ULL << 17ULL ) // 128kib 
//#define NDIM (1ULL << 18ULL ) // 256kib 
//#define NDIM (1ULL << 19ULL ) // 512kib 
//#define NDIM (1ULL << 20ULL ) // 1Mib 
//#define NDIM (1ULL << 21ULL ) // 2Mib 
//#define NDIM (1ULL << 22ULL ) // 4Mib 
#define NDIM (1ULL << 23ULL ) // 8Mib 
//#define NDIM (1ULL << 24ULL ) // 16Mib 
#define TAG 27624

int main(int argc, char **argv) {
  int g_a;
  int *buf, *iptr, sta;
  void *memory;
  int two, dims[2];
  int lo[2],hi[2];
  int me, nproc, nghbr_s, nghbr_r, isrc, nghbr, tag;
  int nelems, size, ldx, ldy;
  int i, j, idx;
  int ok; 
  rapid_handle _rapid_handle;
  mem_region_descriptor region;
  fam_status_t status;
  char name[128];
  int i1,i2,i3,i4,i5,i6;
  void **ptrs;
  MPI_Status mpi_status;
  MPI_Request request;

  /* Intitialize a message passing library */
  MPI_Init(&argc,&argv);

  MPI_Comm_rank(MPI_COMM_WORLD,&me);
  MPI_Comm_size(MPI_COMM_WORLD,&nproc);
  nghbr = (me+1)%nproc;
  nghbr_s = (me+2)%nproc;
  nghbr_r = me-1;
  if (nghbr_r == -1) nghbr_r = nproc-1;
  isrc = (nghbr_r-1);
  if (isrc == -1) isrc = nproc-1;
  if (me == 0) {
    printf("\nExecuting on %d processors\n",nproc);
  }
  /* Allocate some data on CXL device */
  _rapid_handle = rapid_initialize();
  /* Create unique name on each process */
  i1 = me%10;
  idx = (me-i1)/10;
  i2 = idx%10;
  idx = (idx-i2)/10;
  i3 = idx%10;
  idx = (idx-i3)/10;
  i4 = idx%10;
  idx = (idx-i4)/10;
  i5 = idx%10;
  i6 = (idx-i5)/10;
  sprintf(name,"/cmx%010u%010u%1d%d%d%d%d%d",getuid(),getpid(),
      i6,i5,i4,i3,i2,i1);
  printf("p[%d] name: (%s)\n",me,name);
  size = NDIM*sizeof(int);
  //region = rapid_create_region(_rapid_handle,name,size,7);
  //region = rapid_create_aligned_region(_rapid_handle,name, 64, size + 256, 7);
  sta = rapid_posix_memalign(_rapid_handle, &memory, 64, size + 256);
  MPI_Barrier(MPI_COMM_WORLD);
  //status = rapid_region_ptr(region, &memory);
  ptrs = (void**)malloc(nproc*sizeof(void*));
  for (i=0; i<nproc; i++) ptrs[i] = NULL;
  ptrs[me] = memory;
  MPI_Allgather(MPI_IN_PLACE,sizeof(void*),MPI_CHAR,ptrs,
      sizeof(void*),MPI_CHAR,MPI_COMM_WORLD);
  if (me == 0) {
    for (i=0; i<nproc; i++) {
      printf("allocation on process %d: %p\n",i,ptrs[i]);
    }
  }
  iptr = (int*)ptrs[nghbr_r];
  printf("p[%d] iptr: %p\n",me,iptr);

  /* initialize data in rapid allocation using send/recv */
  buf = (int*)malloc(NDIM*sizeof(int));
  rapid_flush_fence_consumer(_rapid_handle,iptr,(size_t)size);
  for (i=0; i<NDIM; i++) {
    buf[i] = nghbr*NDIM+i;
    iptr[i] = -1;
  }
  rapid_flush_fence_producer(_rapid_handle,iptr,(size_t)size);
  MPI_Barrier(MPI_COMM_WORLD);

  /* prepost receive */
  printf("p[%d] posting receive from %d\n",me,isrc);
  rapid_flush_fence_consumer(_rapid_handle, iptr, (size_t)size);
  //rapid_wbinvd(_rapid_handle);
  MPI_Irecv(iptr,NDIM,MPI_INT,isrc,TAG,MPI_COMM_WORLD,&request);
  /* send data */
  printf("p[%d] sending data to %d\n",me,nghbr_s);
//  rapid_flush_fence_consumer(_rapid_handle, ptrs[nghbr_r], (size_t)size);
  MPI_Send(buf,NDIM,MPI_INT,nghbr_s,TAG,MPI_COMM_WORLD);

  /* complete data exchange */
  printf("p[%d] completing receive on %d\n",me,nghbr_r);
  MPI_Wait(&request,&mpi_status);

  rapid_flush_fence_producer(_rapid_handle,iptr,(size_t)size);
  iptr = (int*)ptrs[me];
  MPI_Barrier(MPI_COMM_WORLD);
  /* check values */
  printf("p[%d] checking values\n",me);
  ok = 1;
  long int xx = 0;
  rapid_flush_fence_consumer(_rapid_handle,iptr,(size_t)size);
  for (i=0; i<NDIM; i++) {
    if (iptr[i] != me*NDIM+i && ok) {
      printf("p[%d] [%d] Mismatch value expected: %d actual: %d\n",me, i,
          me*NDIM+i,iptr[i]);
      ok = 0;
    }
    if(iptr[i] != me*NDIM+i) xx++;
  }
  if (ok && me == 0) {
    printf("Test PASSES\n");
  } else if (!ok) {
    printf("Test FAILS on process %d %ld\n",me, xx);
  }
 
  MPI_Barrier(MPI_COMM_WORLD);

  
  //rapid_release_region(region);
  rapid_free(_rapid_handle, memory);
 
  free(buf);
  free(ptrs);
  MPI_Finalize();
}
