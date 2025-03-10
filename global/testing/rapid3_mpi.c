#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>

#include "macdecls.h"
#include "ga.h"
#include "mp3.h"


#include <rapid.h>

//#define LOOP 1073741824
#define LOOP 67108864
#define TAG 27624

int main(int argc, char **argv) {
  int g_a;
  int *buf, *iptr;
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
  MPI_Request request;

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
  size = sizeof(int);
  if (me == nproc-2) {
    region = rapid_create_region(_rapid_handle,name,size,7);
    status = rapid_region_ptr(region, &memory);
  }
  ptrs = (void**)malloc(nproc*sizeof(void*));
  for (i=0; i<nproc; i++) ptrs[i] = NULL;
  if (me == nproc-2) {
    ptrs[me] = memory;
    *((int*)memory) = 0;
    rapid_flush_fence_producer(_rapid_handle,memory,sizeof(int));
  }
  MPI_Allgather(MPI_IN_PLACE,sizeof(void*),MPI_CHAR,ptrs,
      sizeof(void*),MPI_CHAR,MPI_COMM_WORLD);
  if (me == 0) {
    for (i=0; i<nproc; i++) {
      printf("allocation on process %d: %p\n",i,ptrs[i]);
    }
  }
  if (me == 0) {
    printf("Counting up to %d\n",LOOP);
  }

  /* initialize data in rapid allocation using send/recv */
  buf = (int*)malloc(sizeof(int)*LOOP);
  for (i=0; i<LOOP; i++) {
    buf[i] = 0;
  }
  /* loop over counter on all processors except the last one */
  if (me < nproc-1) {
    i=0; 
    while (i<LOOP) {
      int blank;
      /* prepost receive from last processor */
      MPI_Irecv(&i,1,MPI_INT,nproc-1,TAG,MPI_COMM_WORLD,&request);
      /* send a signal to last processor */
      MPI_Send(&blank,1,MPI_INT,nproc-1,TAG,MPI_COMM_WORLD);
      MPI_Wait(&request,&mpi_status);
      if (i<LOOP) buf[i] = 1;
    }
  }
  /* loop over messages from all processors */
  if (me == nproc-1) {
    int blank = 0;
    int imsg;
    MPI_Status status;
    int source;
    int inc = LOOP/1024;
    for (imsg=0; imsg<LOOP+nproc-1; imsg++) {
      MPI_Recv(&blank,1,MPI_INT,MPI_ANY_SOURCE,TAG,MPI_COMM_WORLD,&status);
      source = status.MPI_SOURCE;
      rapid_flush_fence_consumer(_rapid_handle,ptrs[nproc-2],sizeof(int));
      MPI_Send(&(((int*)ptrs)[nproc-2]),1,MPI_INT,source,TAG,MPI_COMM_WORLD);
      ((int*)ptrs)[nproc-2]++;
      rapid_flush_fence_producer(_rapid_handle,ptrs[nproc-2],sizeof(int));
      if (imsg%inc == 0) printf("processing counter %d\n",imsg);
    }
  }

  /* check that counter is correct */
  iptr = (int*)malloc(sizeof(int)*LOOP);
  MPI_Allreduce(buf,iptr,LOOP,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
  ok = 1;
  for (i=0; i<LOOP; i++) {
    if (iptr[i] != 1) ok = 0;
  }

  if (ok && me == 0) {
    printf("Test PASSES\n");
  } else if (!ok) {
    printf("Test FAILS on process %d\n",me);
  }

  if (me == nproc-2) rapid_release_region(region);
  free(buf);
  free(ptrs);
  free(iptr);
  MPI_Finalize();
}
