cmake_minimum_required(VERSION 3.10)
project(doc_scanner_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)

add_library(doc_scoring SHARED src/scoring.cpp)

set_target_properties(doc_scoring PROPERTIES
    PREFIX ""
    OUTPUT_NAME "doc_scoring"
)
