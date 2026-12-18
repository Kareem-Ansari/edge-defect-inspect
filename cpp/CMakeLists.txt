cmake_minimum_required(VERSION 3.16)
project(defect_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # timings are meaningless without optimisation
endif()
add_compile_options(-Wall -Wextra)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# ONNX Runtime comes from the official release archive, unpacked by
# scripts/get_onnxruntime.sh into third_party/onnxruntime.
set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Unpacked ONNX Runtime release")
find_path(ORT_INCLUDE onnxruntime_cxx_api.h
          PATHS "${ONNXRUNTIME_ROOT}/include" "${ONNXRUNTIME_ROOT}/include/onnxruntime" NO_DEFAULT_PATH)
find_library(ORT_LIB onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)
if(NOT ORT_INCLUDE OR NOT ORT_LIB)
  message(FATAL_ERROR "ONNX Runtime not found in ${ONNXRUNTIME_ROOT}. Run scripts/get_onnxruntime.sh first.")
endif()
# Let the programs find the ONNX Runtime library at run time without extra settings.
set(CMAKE_BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")

add_library(core STATIC src/nms.cpp src/detector.cpp)
target_include_directories(core PUBLIC include ${ORT_INCLUDE} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(core PUBLIC ${ORT_LIB} ${OpenCV_LIBS})

add_executable(detect src/detect_main.cpp)
target_link_libraries(detect PRIVATE core)

add_executable(bench src/bench_main.cpp)
target_link_libraries(bench PRIVATE core)

enable_testing()
add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE core)
add_test(NAME core COMMAND test_core)
