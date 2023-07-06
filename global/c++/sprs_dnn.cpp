#include <stdio.h>
#include <iostream>
#include <vector>
#include <string>
#include <cstring>
#include <fstream>

#include "mpi.h"
#include <omp.h>
#include "vars.hpp"
#include "ga.h"


static char *dataset;
static INDPREC neuron;
static INDPREC layer;
static INDPREC batch;
static INDPREC input;
static VALPREC bias;
static std::string inputFileName;
static std::string outFilePath;

int blocksize;

int *weight_matrices;
int currfeat_s;
int nextfeat_s;


FEATPREC *currfeat;
FEATPREC *nextfeat; 

INDPREC *active;   
INDPREC crbatch;

double timeio;
double timetot;
double timeinfer;
double timebalance = 0.0;
double timekernel = 0.0;
double timecopy = 0.0;

INDPREC *numbatch;
INDPREC *batchdispl;

INDPREC *categories;

FEATPREC ReLU(FEATPREC x){
    return x<0.0?0.0:(x>32.0?32.0:x);
 };

double kernel_spmm(INDPREC l) {

  printf("p[%d] (kernel_spmm) Got to 1\n",GA_Nodeid());
  std::memset(nextfeat, 0, sizeof(FEATPREC)*crbatch*neuron);
  std::memset(active, 0, sizeof(INDPREC)*crbatch);
  printf("p[%d] (kernel_spmm) Got to 2\n",GA_Nodeid());
  if (l>0) NGA_Sprs_array_destroy(nextfeat_s);

//  if (l==0) {
//    NGA_Sprs_array_export(weight_matrices[l], "weights.csr");
//    NGA_Sprs_array_export(currfeat_s, "features.csr");
//  }
  double t0 = GA_Wtime();
   // multiply weight matrix by feature matrix, apply constant bias and then
   // apply ReLU activation function
  printf("p[%d] (kernel_spmm) Got to 3\n",GA_Nodeid());
   nextfeat_s = NGA_Sprs_array_matmat_multiply(weight_matrices[l],currfeat_s);
  printf("p[%d] (kernel_spmm) Got to 4\n",GA_Nodeid());
   void *tbias = static_cast<void*>(&bias);
#if INDPREC == int
     NGA_Sprs_array_activate_ReLU(nextfeat_s, tbias, &categories, &crbatch);
#else
     NGA_Sprs_array_activate_ReLU64(nextfeat_s, tbias, &categories, &crbatch);
#endif
#if 0
   // multiply weight matrix by feature matrix, apply constant bias and then
   // apply ReLU activation function
   for (INDPREC i = 0; i < crbatch; i++) {
     for (INDPREC j = 0; j < neuron; j++) {
       VALPREC result = 0;
       for (INDPREC p = csrdispl[l][j]; p < csrdispl[l][j+1]; p++) {
         const INDPREC k = csrindex[l][p];
         result += csrvalue[l][p] * currfeat[i * neuron + k];
       }
       nextfeat[i * neuron + j] = ReLU(result + bias);
       if (nextfeat[i * neuron + j])
         active[i] += 1;
     }
   }
   double t1 = omp_get_wtime();

   // reduce number of features if corresponding entry in active array is 0
   INDPREC feature = 0;
    for(INDPREC i = 0; i < crbatch; i++) {
        if(active[i]) {
            for(INDPREC j = 0; j < neuron; j++) {
                nextfeat[feature * neuron + j] = nextfeat[i * neuron + j];
            }
            // Record features in original matrix that are still active
            categories[feature] = categories[i];
            feature++;
        }
    }
    crbatch = feature;
    FEATPREC *tempfeat = currfeat;
    currfeat = nextfeat;
    nextfeat = tempfeat;
#endif


  printf("p[%d] (kernel_spmm) Got to 5\n",GA_Nodeid());
    currfeat_s = nextfeat_s;
    double t1 = GA_Wtime();
    return double(t1-t0);
}

int main(int argc, char* argv[]) {

    MPI_Init(&argc, &argv);
    GA_Initialize();
    int me = GA_Nodeid();
    parseCommandLine(argc, argv);
    if (inputFileName.empty() || !neuron)
    {
      std::cout << "Input arguments missing...exiting!!!" << std::endl;
      return 0;
    }

    std::ifstream f(inputFileName.c_str());
    if (!f.good())
    {
      std::cout << "Input file path not found...exiting!!!" << std::endl;
      return 0;
    }

    if (!outFilePath.empty())
    {
      std::ifstream f(outFilePath.c_str());
      if (!f.good())
      {
        std::cout << "Output file path not found...exiting!!!" << std::endl;
        return 0;
      }
    }

    dataset = (char*)inputFileName.c_str();
    if (me == 0) {
      std::cout << "Number of processors: "<< GA_Nnodes() << std::endl;
      std::cout << "Input data path: " << dataset << std::endl;
      std::cout << "#Neurons: " << neuron << std::endl;
      std::cout << "#Layers: " << layer << std::endl;
      std::cout << "#Batches: " << batch << std::endl;
      std::cout << "#Inputs: " << input << std::endl;
      std::cout << "Bias: " << bias << std::endl;
    }

    weight_matrices = new int[layer];

    /*
    dataset = "/lus/grand/projects/GRACE/spdnn/dataset";///qfs/projects/pacer/leeh736/dataset"; 
    char *chartemp;
    neuron = 65536;
    layer = 1920;
    batch = 60000;
    input = 392191985; // 392191985; // 98858913; // 25019051; //6374505;
    bias = 0;
    */
    crbatch = batch;
    currfeat = new FEATPREC[neuron*(long)crbatch];
    nextfeat = new FEATPREC[neuron*(long)crbatch];
  
    active = new int [crbatch];
    categories = new INDPREC[crbatch];

    if (me == 0) {
      printf("%d neurons, %d layers", neuron, layer) ;
      printf("\n");
      printf("READING WEIGHTS\n");
    }
    readweights();
    if (me == 0) printf("READING INPUT\n");
    readinput();

    for(int k = 0; k < crbatch; k++){
      active[k] = neuron;
      categories[k] = k;
    }
    
    if (me == 0) {
      printf("INFERENCE......\n");
      printf("for %d layers......\n", layer);
    }
    double spmm_times = 0; 
    clock_t total_start = clock();
    for(int i = 0; i < layer; ++i) {
      if (me == 0) {
        printf("[%d]", i);
        fflush(stdout);
      }
      auto t = kernel_spmm(i);
      spmm_times += double(t);
      if (me == 0) {
        printf(":(%lf)\n", t);
        fflush(stdout);
      }
    }
    clock_t end_start = clock();
    auto gemm_time = double(spmm_times);
    auto all_time = double(end_start - total_start)  / CLOCKS_PER_SEC;
    if (me == 0) {
      printf("Inference time : %lfs, %lfs, %f TTEPS\n", gemm_time,
          all_time, long((long)batch * (long)neuron * 32 * layer)
          / gemm_time / 1e12);
    }
	 
    std::string slayer = std::to_string(layer);
    std::string sneuron = std::to_string(neuron);
    std::string sbatch = std::to_string(batch);
    if (me == 0) {
#if defined(USE_OMP_HOST)
      std::string outfilename = outFilePath + "/" + slayer + "-"
        + sneuron + "-" + sbatch + "cpu-results.txt";
#else
      std::string outfilename = outFilePath + "/" + slayer + "-"
        + sneuron + "-" + sbatch + "gpu-results.txt";
#endif

      std::cout << "Storing output results in: " << outfilename << std::endl;
      std::ofstream ofile(outfilename);
      if (ofile.is_open())
      {
        for (INDPREC i = 0; i < crbatch; i++)
          ofile << categories[i] + 1 << "\n";
      }
      ofile.close();
    }

    for (int l=0; l<layer; l++) {
      NGA_Sprs_array_destroy(weight_matrices[l]);
    }

    delete weight_matrices;
    GA_Terminate();
    MPI_Finalize();
    return 0;
}

void readweights(){
  int me = GA_Nodeid();
  INDPREC **csrdispl;   
  INDPREC **csrindex;
  VALPREC **csrvalue;
  csrdispl = new INDPREC*[layer];
  csrindex = new INDPREC*[layer];
  csrvalue = new VALPREC*[layer];
  // Set up data structures for weight matrices
  long totnz = 0;
    for(INDPREC l = 0; l < layer; l++){
        INDPREC rownz[neuron];
        // number of non-zeros per row is 32
        for(INDPREC n = 0; n < neuron; n++)
            rownz[n] = 32;
        csrdispl[l] = new INDPREC[neuron+1];
        csrdispl[l][0] = 0;
        // calculate displacement for each row
        for(INDPREC n = 1; n < neuron+1; n++)
            csrdispl[l][n] = csrdispl[l][n-1]+rownz[n-1];
        totnz += csrdispl[l][neuron];
        csrindex[l] = new INDPREC[csrdispl[l][neuron]];
        csrvalue[l] = new VALPREC[csrdispl[l][neuron]];
    }

    if (me == 0) {
      printf("weights: %ld (%f GB)\n",totnz,totnz*(sizeof(INDPREC)
            +sizeof(VALPREC))/1.0e9);
    }
    
    char filename[500];
    sprintf(filename,"%s/neuron%d.bin",dataset,neuron);
    if (me == 0) {
      printf("open filename = %s\n", filename);
    }
    FILE *weightf = fopen(filename,"rb");
    for(INDPREC l = 0; l < layer; l++){
        INDPREC *row = new INDPREC[csrdispl[l][neuron]];
        INDPREC *col = new INDPREC[csrdispl[l][neuron]];
        VALPREC *val = new VALPREC[csrdispl[l][neuron]];
        fread(row, sizeof(INDPREC), csrdispl[l][neuron], weightf);
        fread(col, sizeof(INDPREC), csrdispl[l][neuron], weightf);
        fread(val, sizeof(VALPREC), csrdispl[l][neuron],weightf);
        INDPREC rownz[neuron];
        for(INDPREC n = 0; n < neuron; n++)
            rownz[n] = 0;
        for(INDPREC n = 0; n < csrdispl[l][neuron]; n++){
            csrindex[l][csrdispl[l][row[n]-1]+rownz[row[n]-1]] = col[n]-1;
            csrvalue[l][csrdispl[l][row[n]-1]+rownz[row[n]-1]] = val[n];
            rownz[row[n]-1]++;
        }
        delete[] row;
        delete[] col;
        delete[] val;
    }
    fclose(weightf);
    // Create global arrays containing weight matrices
    for(INDPREC l = 0; l < layer; l++){
      int64_t idim = (int64_t)neuron;
      int64_t jdim = (int64_t)neuron;
      if (sizeof(VALPREC) == sizeof(float)) {
        weight_matrices[l] = NGA_Sprs_array_create64(idim, jdim, C_FLOAT);
      } else {
        weight_matrices[l] = NGA_Sprs_array_create64(idim, jdim, C_DBL);
      }
      int s_a = weight_matrices[l];
      // Only add elements on process 0, then distribute to other processes
      if (me == 0) {
        for(INDPREC n = 0; n < neuron; n++) {
          int jmin = csrdispl[l][n];
          int jmax = csrdispl[l][n+1];
          int64_t ii = n;
          for (int j=jmin; j<jmax; j++) {
            int64_t jj = static_cast<int64_t>(csrindex[l][j]);
            NGA_Sprs_array_add_element64(s_a,ii,jj,&csrvalue[l][j]);
          }
        }
      }
      // Distribute using a collective operation
      NGA_Sprs_array_assemble(s_a);
    }
    for(INDPREC l = 0; l < layer; l++){
      delete [] csrdispl[l];
      delete [] csrindex[l];
      delete [] csrvalue[l];
    }
    delete [] csrdispl;
    delete [] csrindex;
    delete [] csrvalue;
}


void readinput(){
    char filename[500];
    int me = GA_Nodeid();
    if (me == 0) {
      printf("features: %ld (%f GB)\n",neuron*(long)batch*2,
          neuron*(long)batch*2*sizeof(FEATPREC)/1.0e9);
    }
    sprintf(filename, "%s/sparse-images-%d.bin", dataset, neuron);
    FILE *inputf = fopen(filename,"rb");
    INDPREC *row = new INDPREC[input];
    INDPREC *col = new INDPREC[input];
    VALPREC *val = new VALPREC[input];
    fread(row,sizeof(INDPREC),input,inputf);
    fread(col,sizeof(INDPREC),input,inputf);
    fread(val,sizeof(VALPREC),input,inputf);
    fclose(inputf);
#if 0
    for(long n = 0; n < neuron * (long)batch; n++)
        currfeat[n] = 0.0;
    for(int n = 0; n < input; n++) {
        if(col[n] - 1 < batch) {
            currfeat[(col[n] - 1) * (long)neuron + row[n] - 1] = val[n];
        }
    }
#else
    int64_t idim = (int64_t)neuron;
    int64_t jdim = (int64_t)batch;
    if (sizeof(VALPREC) == sizeof(float)) {
      currfeat_s = NGA_Sprs_array_create64(idim, jdim, C_FLOAT);
    } else {
      currfeat_s = NGA_Sprs_array_create64(idim, jdim, C_DBL);
    }
    int64_t ii, jj;
    VALPREC cval;
    // only add elements on process 0
    if (me == 0) {
      for (int n = 0; n<input; n++) {
        ii = (int64_t)(row[n]-1);
        jj = (int64_t)(col[n]-1);
        cval = (VALPREC)val[n];
        NGA_Sprs_array_add_element64(currfeat_s,ii,jj,&cval);
      }
    }
    NGA_Sprs_array_assemble(currfeat_s);
#endif
    delete[] row;
    delete[] col;
    delete[] val;
}

void parseCommandLine(int argc, char** const argv)
{
  int ret;
  optind = 1;

  while ((ret = getopt(argc, argv, "f:o:l:b:i:n:a:h")) != -1) {
    switch (ret) {
      case 'f':
        inputFileName.assign(optarg);
        break;
      case 'o':
        outFilePath.assign(optarg);
        break;
      case 'a':
        batch = atoi(optarg);
        break;
      case 'l':
        layer = atoi(optarg);
        break;
      case 'n':
        neuron = atoi(optarg);
        break;
      case 'i':
        input = atoi(optarg);
        break;
      case 'b':
        bias = atof(optarg);
        break;
      case 'h':
        std::cout << "./inference -f <file-path> -i <input>"
          " -o <output path> -a <#batches> -n <#neurons>"
          " -l <#layers> -b <bias>" << std::endl;
        break;  
     default:
        assert(0 && "Should not reach here!!");
        break;
    }
  }
} // parseCommandLine
