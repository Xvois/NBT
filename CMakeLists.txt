cmake_minimum_required(VERSION 3.30)
project(NBT)

set(CMAKE_OSX_ARCHITECTURES "arm64")

set(CMAKE_CXX_STANDARD 20)

# Add the include directory for header files, the src library needs it as well
include_directories(include)

# Add the src directory
add_subdirectory(src)

# Find GLFW, GLEW, GLU and HDF5 packages
find_package(glfw3 3.3 REQUIRED)
find_package(GLEW REQUIRED)
find_package(OpenGL REQUIRED)
find_package(HDF5 COMPONENTS C CXX)
find_package(OpenMP)

# CUDA force kernel, skipped on Apple targets and when nvcc is missing
option(NBT_ENABLE_CUDA "Build the CUDA force kernel" ON)

set(NBT_CUDA_SOURCES)
if(NBT_ENABLE_CUDA AND NOT APPLE)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_ARCHITECTURES 75) # Turing, the 2080 Ti
        set(NBT_CUDA_SOURCES src/ForceKernel.cu src/DeviceTree.cu)
        message(STATUS "CUDA force kernel enabled")
    else()
        message(STATUS "No CUDA compiler found, forces will run on the CPU")
    endif()
endif()

add_executable(NBT main.cpp
        include/fVector3.h
        src/fVector3.cpp
        include/Particle.h
        src/Particle.cpp
        include/OctTree.h
        src/OctTree.cpp
        src/Physics.cpp
        src/GalaxyInitializer.cpp
        include/Equilibrium.h
        src/Equilibrium.cpp
        include/Diagnostics.h
        src/Diagnostics.cpp
        include/Hdf5SnapshotWriter.h
        src/Hdf5SnapshotWriter.cpp
        include/DeviceNode.h
        include/ForceKernel.h
        include/DeviceTree.h
        include/Dynamics.h
        src/Dynamics.cpp
        ${NBT_CUDA_SOURCES}
)

# Physics tests: same integrator and tree, no window, prints a table per test.
option(NBT_BUILD_TESTS "Build the physics test binary" ON)

if(NBT_BUILD_TESTS)
    add_executable(nbt_tests tests/physics_tests.cpp)
    target_include_directories(nbt_tests PRIVATE include)
    target_link_libraries(nbt_tests src glfw GLEW::GLEW OpenGL::GL OpenGL::GLU)
    if(NBT_CUDA_SOURCES)
        target_sources(nbt_tests PRIVATE ${NBT_CUDA_SOURCES})
        target_compile_definitions(nbt_tests PRIVATE NBT_HAVE_CUDA)
        set_target_properties(nbt_tests PROPERTIES CUDA_ARCHITECTURES 75)
    endif()
    if(HDF5_FOUND)
        target_compile_definitions(nbt_tests PRIVATE NBT_HAVE_HDF5)
        target_include_directories(nbt_tests PRIVATE ${HDF5_INCLUDE_DIRS})
        target_link_libraries(nbt_tests ${HDF5_LIBRARIES})
    endif()
endif()

if(NBT_CUDA_SOURCES)
    target_compile_definitions(NBT PRIVATE NBT_HAVE_CUDA)
endif()

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O2")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2")

# Link GLFW, GLEW and the OpenGL libraries
target_link_libraries(NBT glfw GLEW::GLEW OpenGL::GL OpenGL::GLU)

# OpenMP for the energy sum in the diagnostics
if(OpenMP_CXX_FOUND)
    target_link_libraries(NBT OpenMP::OpenMP_CXX)
    target_link_libraries(src OpenMP::OpenMP_CXX)
endif()

if(HDF5_FOUND)
    target_compile_definitions(NBT PRIVATE NBT_HAVE_HDF5)
    target_include_directories(NBT PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(NBT ${HDF5_LIBRARIES})
endif()
