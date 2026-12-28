cmake_minimum_required(VERSION 3.22)
project(leapp_bundle_consumer LANGUAGES CXX)

find_package(leapp-rt CONFIG REQUIRED)

add_executable(consumer main.cc)
target_link_libraries(consumer PRIVATE lrt::runtime)

option(LEAPP_TEST_CUDA "Enable the installed consumer's TensorRT test on CUDA device 0" OFF)
if(LEAPP_TEST_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(consumer PRIVATE LEAPP_TEST_CUDA)
  target_link_libraries(consumer PRIVATE CUDA::cudart)
endif()
