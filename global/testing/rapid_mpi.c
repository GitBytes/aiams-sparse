#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>

#include "macdecls.h"
#include "ga.h"
#include "mp3.h"


#include <rapid.h>

#define NDIM 4096
#define TAG 27624

int main(int argc, char **argv) {
  int g_a;
  int *buf, *iptr;
  void *memory;
  int two, dims[2];
  int lo[2],hi[2];
  int me, nproc, nghbr, isrc, tag;
  int nelems, size, ldx, ldy;
  int i, j, idx;
  int ok; 
  rapid_handle _rapid_handle;
  mem_region_descriptor region;
  fam_status_t status;
  char name[31];
  int i1,i2,i3,i4,i5,i6;
  MPI_Status mpi_status;
  MPI_Request request;

  /* Intitialize a message passing library */
  MPI_Init(&argc,&argv);

  MPI_Comm_rank(MPI_COMM_WORLD,&me);
  MPI_Comm_size(MPI_COMM_WORLD,&nproc);
  nghbr = (me+1)%nproc;
  isrc = (me-1);
  if (isrc == -1) isrc = nproc-1;
  if (me == 0) {
    printf("\nExecuting on %d processesors\n",nproc);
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
  region = rapid_create_region(_rapid_handle,name,size,7);
  status = rapid_region_ptr(region, &memory);
  iptr = (int*)memory;
  printf("p[%d] iptr: %p\n",me,iptr);

  /* initialize data in rapid allocation using send/recv */
  buf = (int*)malloc(NDIM*sizeof(int));
  for (i=0; i<NDIM; i++) {
    buf[i] = nghbr*NDIM+i;
  }
  /* prepost receive */
  printf("p[%d] posting receive from %d\n",me,isrc);
  MPI_Irecv(iptr,NDIM,MPI_INT,isrc,TAG,MPI_COMM_WORLD,&request);
  /* send data */
  printf("p[%d] sending data to %d\n",me,nghbr);
  MPI_Send(buf,NDIM,MPI_INT,nghbr,TAG,MPI_COMM_WORLD);
  /* complete data exchange */
  printf("p[%d] completing receive\n",me);
  MPI_Wait(&request,&mpi_status);

  /* check values */
  ok = 1;
  for (i=0; i<NDIM; i++) {
    if (iptr[i] != me*NDIM+i && ok) {
      printf("p[%d] Mismatch value expected: %d actual: %d\n",me,
          me*NDIM+i,iptr[i]);
      ok = 0;
    }
  }
  if (ok && me == 0) {
    printf("Test PASSES\n");
  } else if (!ok) {
    printf("Test FAILS on process %d\n",me);
  }

  MPI_Finalize();
}
