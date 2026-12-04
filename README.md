# Beginner 3D N-body simulator

This project simulates particles pulling on each other through gravity. The C++ program calculates the motion on the CPU or with CUDA and saves CSV files. The Python script turns those files into two PNG plots.

## Files

| File | What it does |
| --- | --- |
| `main.cpp` | Particle data, CPU and CUDA gravity, leapfrog steps, and CSV output |
| `plot.py` | Draws particle paths and energy from the CSV files |
| `requirements.txt` | Python plotting dependency |

The `outputs/` folder contains results. The old results are kept for reference; running a new simulation in the same output folder replaces its CSV files.

## CPU build and run

You need a C++17 compiler such as `g++`.

```bash
g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o nbody
./nbody
```

The default run is a two-particle binary on the CPU. It writes `outputs/cpu_binary/trajectories.csv` and `outputs/cpu_binary/diagnostics.csv`.

## CUDA build and run

You need the NVIDIA CUDA Toolkit and a compatible NVIDIA GPU. On this machine, the host compiler is GCC 15 and the RTX 3050 uses architecture `sm_86`:

```bash
nvcc -x cu -std=c++17 -O2 -ccbin=/usr/bin/g++-15 -arch=sm_86 main.cpp -o nbody-cuda
./nbody-cuda cuda binary
```

The CUDA run writes `outputs/cuda_binary/`. The `-x cu` flag tells `nvcc` to compile `main.cpp` as CUDA source, so the project needs only one simulation source file. Change the compiler path and architecture flag for a different computer. The `g++` build supports only `cpu`; the `nvcc` build supports both `cpu` and `cuda`.

To choose a preset and settings, give positional arguments in this order:

```text
./nbody [backend] [preset] [particles] [steps] [dt] [softening] [output_folder]
```

Examples:

```bash
./nbody cpu binary 2 3142 0.002 0.01 outputs/my_cpu_binary
./nbody-cuda cuda binary 2 3142 0.002 0.01 outputs/my_cuda_binary
./nbody-cuda cuda disk 64 2000 0.002 0.02 outputs/my_cuda_disk
./nbody cpu cluster 64 1000 0.001 0.05 outputs/my_cpu_cluster
```

`backend` is `cpu` or `cuda`. `preset` is `binary`, `disk`, or `cluster`. The binary preset requires exactly two particles. If you omit arguments, the defaults are CPU, binary, 2 particles, 4000 steps, `dt = 0.002`, and softening `0.01`. Softening must be positive. Disk and cluster default to 64 particles. The random presets use a fixed seed of 42. One CSV sample is saved every ten steps, plus the initial and final state.

## Make plots

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python plot.py outputs/my_cuda_binary
```

The script writes `trajectories.png` and `energy.png` in the same output folder. For the default CPU run, use `.venv/bin/python plot.py outputs/cpu_binary`.

## How the program works

1. `Particle` stores position, velocity, acceleration, and mass. Each position, velocity, and acceleration is a `Vec3` with `x`, `y`, and `z` numbers.
2. `make_particles()` creates the starting configuration.
3. `calculate_accelerations_cpu()` loops over every pair of particles and sums gravitational acceleration.
4. `leapfrog_step()` updates velocity by half a step, position by one step, recalculates gravity, then updates velocity by another half step.
5. `save_sample()` writes positions and energy/momentum measurements to CSV.

For CUDA, `gravity_kernel()` computes the same sum. It gives each particle its own GPU thread. `calculate_accelerations_cuda()` copies the particle array to GPU memory, launches the kernel, waits for it to finish, and copies the results back. GPU memory is allocated once at the start of a CUDA run. The integration and CSV writing still happen on the CPU. This simple approach transfers the whole particle array each step, so CUDA can be slower than the CPU for small particle counts.

Gravity uses normalized units with `G = 1`:

```text
a_i = sum over j != i of m_j (r_j - r_i) / (|r_j - r_i|² + ε²)^(3/2)
```

`ε` is the softening value. It prevents the force from becoming infinite when particles get very close. The total energy is kinetic plus potential energy:

```text
K = sum over i of 1/2 m_i |v_i|²
U = -sum over i < j of m_i m_j / sqrt(|r_j - r_i|² + ε²)
E = K + U
```

The direct gravity calculation takes roughly `N²` operations per step for `N` particles on either backend. The timestep is fixed, so reduce `dt` if an orbit looks unstable or energy changes too much.

## C++ syntax used here

- `struct` groups related values, such as the four fields of a particle.
- `std::vector<Particle>` is a list of particles whose length is chosen at runtime.
- `&` in a function parameter shares the original list instead of copying it. `const` means the function only reads it.
- `for` repeats work for each particle; `if` chooses which branch to run.
- `std::ofstream` writes text to a file. The `<<` operator appends values to that file.
- `double` stores the simulation's decimal values; `int` stores counts and step numbers.
- `#ifdef __CUDACC__` includes CUDA code only when compiling with `nvcc`.
- `__global__` marks a function that runs on the GPU. `<<<blocks, threads_per_block>>>` launches it; `blockIdx`, `blockDim`, and `threadIdx` identify the current thread.
- `cudaMalloc`, `cudaMemcpy`, and `cudaFree` allocate, copy, and release GPU memory.

## Read the code in this order

Start at `main()` near the bottom of `main.cpp` to see the program flow. Then read `make_particles()`, `calculate_accelerations_cpu()`, `leapfrog_step()`, and `save_sample()`. Finally, compare the CPU loop with `gravity_kernel()` and read `calculate_accelerations_cuda()` to see how data moves between the CPU and GPU. The plotting script is separate and only reads the CSV files.
# n-body-simulation
