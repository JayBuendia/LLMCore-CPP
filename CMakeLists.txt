cmake_minimum_required(VERSION 3.20)

project(LLMCoreCPP VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(llmcore
    src/attention_layouts.cpp
    src/gemm.cpp
    src/kv_cache.cpp
    src/online_softmax.cpp
    src/rope.cpp
    src/speculative.cpp
)

target_include_directories(llmcore PUBLIC include)

if(MSVC)
    target_compile_options(llmcore PRIVATE /W4)
else()
    target_compile_options(llmcore PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(llmcore_cli src/main.cpp)
target_link_libraries(llmcore_cli PRIVATE llmcore)

include(CTest)
if(BUILD_TESTING)
    add_executable(llmcore_tests tests/test_labs.cpp)
    target_link_libraries(llmcore_tests PRIVATE llmcore)
    add_test(NAME llmcore_tests COMMAND llmcore_tests)
endif()
