Sample configuration script

```
rm -rf CMake*

cmake -DGA_RUNTIME:STRING="MPI_PROGRESS_RANK" \
      -DCMAKE_INSTALL_PREFIX:STRING="/home/d3g293/ga-rapid/build_pr/install" \
      -DCMAKE_BUILD_TYPE:STRING="Debug" \
      -DCMAKE_VERBOSE_MAKEFILE:BOOL=TRUE \
      -DENABLE_I8=TRUE \
      -DENABLE_RAPID=TRUE \
      -DRAPID_ROOT_DIR:STRING="/share/micron/rapid/install/gcc-debug" \
      -DGLOBALARRAYS_TEST_TIMEOUT=240 \
      -DGA_TEST_NPROCS=5 \
      ..
```

To run code on a typical configuration using the progress ranks runtime,
configure to run on 2 nodes each using 3 processors for a total of 6 processors.
The executable will actually use 4 processors to run the application and will
reserve 2 processors, one on each node, to handle communication between nodes.
