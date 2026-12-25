cmake_minimum_required(VERSION 3.20)
project(tensorc LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(LLVM REQUIRED CONFIG)
message(STATUS "LLVM ${LLVM_PACKAGE_VERSION}")

separate_arguments(DEFS NATIVE_COMMAND ${LLVM_DEFINITIONS})
llvm_map_components_to_libnames(LIBS core support orcjit native passes)

add_executable(smoke smoke.cpp)
target_include_directories(smoke SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_compile_definitions(smoke PRIVATE ${DEFS})
target_link_libraries(smoke PRIVATE ${LIBS})

add_executable(tensorc
    src/main.cpp
    src/lexer.cpp
    src/parser.cpp
    src/graph.cpp
    src/interpreter.cpp
    src/fusion.cpp
    src/jit.cpp
)
target_compile_options(tensorc PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(tensorc SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_compile_definitions(tensorc PRIVATE ${DEFS})
target_link_libraries(tensorc PRIVATE ${LIBS})

include(CTest)
if(BUILD_TESTING)
    add_test(
        NAME tensorc_cli
        COMMAND bash "${CMAKE_SOURCE_DIR}/tests/test_cli.sh"
                     "$<TARGET_FILE:tensorc>"
                     "${CMAKE_SOURCE_DIR}/examples"
    )
endif()