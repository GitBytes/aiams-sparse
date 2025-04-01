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

#define NDIM 8388608
//#define NDIM 4096
#define TAG 27624

int main(int argc, char **argv) {
  int g_a;
  int *buf, *iptr, sta;
  void *memory;
  int two, dims[2];
  int lo[2],hi[2];
  int me, nproc, isrc, tag;
  int nelems, size, ldx, ldy;
  int i, j, idx;
  int ok; 
  rapid_handle _rapid_handle;
  mem_region_descriptor region;
  fam_status_t status;
  char name[31];
  int i1,i2,i3,i4,i5,i6;
  void **ptrs;
  MPI_Status mpi_status;
  MPI_Request *reqs;
  int *rqueue;

  /* Intitialize a message passing library */
  MPI_Init(&argc,&argv);

  MPI_Comm_rank(MPI_COMM_WORLD,&me);
  MPI_Comm_size(MPI_COMM_WORLD,&nproc);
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
  //region = rapid_create_aligned_region(_rapid_handle,name, 64,size,7);
  sta = rapid_posix_memalign(_rapid_handle, &memory, 64,size+256);
  //status = rapid_region_ptr(region, &memory);
  reqs = (MPI_Request*)malloc(nproc*sizeof(MPI_Request));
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

  /* initialize data in rapid allocation using send/recv */
  buf = (int*)malloc(NDIM*sizeof(int));
  for (i=0; i<NDIM; i++) {
    buf[i] = me*NDIM+i;
  }
  /* prepost receive on last processor */
  for (i=0; i<nproc; i++) rapid_flush_fence_consumer(_rapid_handle,(void *)ptrs[i],(size_t)size+256);
  if (me == nproc-1) {
    printf("p[%d] posting receives\n",me);
    for (i=0; i<nproc; i++) {
      iptr = (int*)ptrs[i];
      rapid_flush_fence_consumer(_rapid_handle,iptr,(size_t)size+256);
      MPI_Irecv(iptr,NDIM,MPI_INT,i,TAG,MPI_COMM_WORLD,&reqs[i]);
      rapid_flush_fence_producer(_rapid_handle,iptr,(size_t)size+256);
    }
  }
  /* send data */
  printf("p[%d] sending data to %d\n",me,nproc-1);
  rapid_flush_fence_consumer(_rapid_handle,(void *)ptrs[me],(size_t)size+256);
  MPI_Send(buf,NDIM,MPI_INT,nproc-1,TAG,MPI_COMM_WORLD);
  /* complete data exchange */
  if (me == nproc-1) {
#if 1
    int flag;
    int rcnt = nproc-1;
    printf("p[%d] completing receives in random order\n",me);
    rqueue = (int*)malloc(nproc*sizeof(int));
    for (i=0; i<nproc; i++) rqueue[i] = i;
    while(rcnt >= 0) {
      for (i=0; i<=rcnt; i++) {
        //rapid_flush_fence_consumer(_rapid_handle,ptrs[rqueue[i]],(size_t)size);
        MPI_Test(&reqs[rqueue[i]],&flag,&mpi_status);
        if (flag) {
          printf("p[%d] Completing receive from process %d\n",me,rqueue[i]);
          //rapid_flush_fence_consumer(_rapid_handle,iptr,(size_t)size);
          iptr = (int*)ptrs[rqueue[i]];
          rapid_flush_fence_producer(_rapid_handle,iptr,(size_t)size);
          rcnt--;
          for (j=i; j<=rcnt; j++) {
            rqueue[j] = rqueue[j+1];
          }
        }
      }
    }
    free(rqueue);
#else
    printf("p[%d] completing receives consecutively\n",me);
    for (i=0; i<nproc; i++) {
      MPI_Wait(&reqs[i],&mpi_status);
    }
#endif
  }
  MPI_Barrier(MPI_COMM_WORLD);
  /* check values */
  printf("p[%d] checking values\n",me);
  ok = 1;
  int xxx =0;
  iptr = (int*)ptrs[me];
  rapid_flush_fence_consumer(_rapid_handle,iptr,(size_t)size+256);
  for (i=0; i<NDIM; i++) {
    if (iptr[i] != me*NDIM+i && ok) {
      printf("p[%d] Mismatch value expected: %d actual: %d\n",me,
          me*NDIM+i,iptr[i]);
      ok = 0;
      xxx++;
    }
    if (iptr[i] != me*NDIM+i) xxx++;
  }
  if (ok && me == 0) {
    printf("Test PASSES\n");
  } else if (!ok) {
    printf("Test FAILS on process %d -- %d\n",me, xxx);
  }

  //rapid_release_region(region);
  rapid_free(_rapid_handle, memory);
  free(buf);
  free(ptrs);
  free(reqs);
  MPI_Finalize();
}
