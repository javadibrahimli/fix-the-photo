cmake_minimum_required(VERSION 3.22.1)
project(fixphoto_ocr LANGUAGES CXX)

add_library(fixphoto_ocr SHARED reading_direction.cpp)
target_compile_features(fixphoto_ocr PRIVATE cxx_std_17)
target_compile_options(fixphoto_ocr PRIVATE -Wall -Wextra -Werror)
target_link_libraries(fixphoto_ocr PRIVATE dl)
