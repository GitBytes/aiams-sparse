#include <stdlib.h>
#include <math.h>
#include <stdio.h>

#include "macdecls.h"
#include "ga.h"
#include "mp3.h"

#define NDIM 4096

int main(int argc, char **argv) {
  int g_a;
  int *buf;
  int two, dims[2];
  int lo[2],hi[2];
  int me, nproc, nghbr;
  int nelems, ldx, ldy;
  int i, j, idx;
  int ok; 

  /* Intitialize a message passing library */
  MP_INIT(argc,argv);

  /* Initialize GA */
  NGA_Initialize();
  me = GA_Nodeid();
  nproc = GA_Nnodes();
  two = 2;
  if (me == 0) {
    printf("\nExecuting on %d processesors\n",nproc);
  }

  /* Create a global array */
  dims[0] = NDIM;
  dims[1] = NDIM;
  g_a = NGA_Create_handle();
  NGA_Set_data(g_a,two,dims,C_INT);
  NGA_Allocate(g_a);

  if (me == 0) {
    printf("\nCompleted array setup\n");
  }
  /* Fill local buffer with data for next higher processor */
  nghbr = (me+1)%nproc;
  NGA_Distribution(g_a,nghbr,lo,hi);
  ldx = (hi[0]-lo[0]+1);
  ldy = (hi[1]-lo[1]+1);
  nelems = ldx*ldy;
  buf = (int*)malloc(nelems*sizeof(int));
  for (i=lo[0]; i<=hi[0]; i++) {
    for (j=lo[1]; j<=hi[1]; j++) {
      idx = j-lo[1] + (i-lo[0])*ldy;
      buf[idx] = j + i*dims[1];
    }
  }

  /* Copy data to GA */
  NGA_Put(g_a,lo,hi,buf,&ldy);
  GA_Sync();
  free(buf);
  if (me == 0) {
    printf("\nCopied data to array\n");
  }

  /* Read data from GA */
  nghbr = (me-1);
  if (nghbr == -1) nghbr = nproc-1;
  NGA_Distribution(g_a,nghbr,lo,hi);
  ldx = (hi[0]-lo[0]+1);
  ldy = (hi[1]-lo[1]+1);
  nelems = ldx*ldy;
  buf = (int*)malloc(nelems*sizeof(int));
  NGA_Get(g_a,lo,hi,buf,&ldy);
  if (me == 0) {
    printf("\nRead data from array\n");
  }

  /* Check data for correctness */
  ok = 1;
  for (i=lo[0]; i<=hi[0]; i++) {
    for (j=lo[1]; j<=hi[1]; j++) {
      idx = j-lo[1] + (i-lo[0])*ldy;
      if (buf[idx] != j + i*dims[1]) {
        ok = 0;
      }
    }
  }

  if (ok && me == 0) {
    printf("Test passed\n");
  } else if (!ok) {
    printf("Test FAILED on process %d\n",me);
  }
  GA_Destroy(g_a);

  NGA_Terminate();
  /**
   *  Tidy up after message-passing library
   */
  MP_FINALIZE();
}
