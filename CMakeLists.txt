cmake_minimum_required(VERSION 3.20)
project(tensorc LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(LLVM REQUIRED CONFIG)
message(STATUS "LLVM ${LLVM_PACKAGE_VERSION}")

add_executable(smoke smoke.cpp)
target_include_directories(smoke SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
separate_arguments(DEFS NATIVE_COMMAND ${LLVM_DEFINITIONS})
target_compile_definitions(smoke PRIVATE ${DEFS})
llvm_map_components_to_libnames(LIBS core support orcjit native passes)
target_link_libraries(smoke PRIVATE ${LIBS})

add_executable(tensorc
    src/main.cpp
    src/lexer.cpp
    src/parser.cpp
    src/graph.cpp
    src/interpreter.cpp
)
target_compile_options(tensorc PRIVATE -Wall -Wextra -Wpedantic)