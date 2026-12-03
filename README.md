# NBT

N body gravity simulation in C++.

Barnes-Hut tree for the forces, OpenGL for the view, HDF5 for the snapshots that the python scripts in tools/ plot. The tree can be drawn over the particles while it runs.

cmake to build, needs glfw, glew, glu and hdf5. Where nvcc is there it also builds the CUDA force kernel and uses it by default, --no-gpu forces the CPU path, and --headless --steps N runs it without a window.
