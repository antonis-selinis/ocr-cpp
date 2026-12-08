cmake_minimum_required(VERSION 3.16)
project(ocrcpp VERSION 1.0.0 LANGUAGES CXX)

# Built on its own: also build the "ocr" command-line demo.
# Used from another project (add_subdirectory / FetchContent): just the library.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(OCRCPP_TOP_LEVEL ON)
else()
    set(OCRCPP_TOP_LEVEL OFF)
endif()
option(OCRCPP_BUILD_CLI "Build the ocr command-line tool" ${OCRCPP_TOP_LEVEL})

find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn imgcodecs OPTIONAL_COMPONENTS geometry)
if(OpenCV_VERSION VERSION_LESS 5.0)
    message(WARNING "ocr-cpp: OpenCV ${OpenCV_VERSION} builds, but only OpenCV 5 can load the bundled PP-OCRv6 models.")
endif()

add_library(ocrcpp STATIC src/ocr.cpp)
add_library(ocrcpp::ocrcpp ALIAS ocrcpp)
target_compile_features(ocrcpp PUBLIC cxx_std_17)
target_include_directories(ocrcpp PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_include_directories(ocrcpp PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ocrcpp PUBLIC ${OpenCV_LIBS})
if(MSVC)
    target_compile_options(ocrcpp PRIVATE /utf-8)
endif()

# Where the models are, for projects that use this library.
set(OCRCPP_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/models" CACHE INTERNAL "ocr-cpp models folder")

if(OCRCPP_BUILD_CLI)
    add_executable(ocr tools/ocr_cli.cpp)
    target_link_libraries(ocr PRIVATE ocrcpp)
    # Put the models next to the program so it runs from anywhere.
    add_custom_command(TARGET ocr POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/models" "$<TARGET_FILE_DIR:ocr>/models")
endif()

install(TARGETS ocrcpp ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY models/ DESTINATION share/ocrcpp/models)
