#include <stdio.h>
#include <iostream>
#include <vector>
#include <string>
#include <cstring>
#include <fstream>
#include <cassert>

#include "mpi.h"
#include <omp.h>
#include "ga.h"
#include "ga-mpi.h"
#include "utils.hpp"
#include "graph.hpp"

int main(int argc, char* argv[]) {
  int s_a;
  std::string filename(argv[1]);

  MPI_Init(&argc, &argv);
  GA_Initialize();
  int me = GA_Nodeid();
  int nprocs = GA_Nnodes();
  int ppern = GA_Cluster_nprocs(GA_Cluster_proc_nodeid(me));
  MPI_Comm comm = GA_MPI_Comm();

  BinaryEdgeList list(comm);
  Graph *graph;

  printf("p[%d] nprocs: %d ppern: %d file: (%s)\n",me,nprocs,ppern,filename.c_str());
  graph = list.read(me,nprocs,ppern,filename);
  printf("p[%d] completed read file\n",me);
  s_a = graph->create_sparse_matrix();
  printf("p[%d] completed create_sparse_matrix\n",me);

  NGA_Sprs_array_export(s_a,"graph.matrix");

  int s_b = NGA_Sprs_array_matmat_multiply(s_a, s_a);

  NGA_Sprs_array_destroy(s_a);
  NGA_Sprs_array_destroy(s_b);
  GA_Terminate();
  MPI_Finalize();
  return 0;
}
