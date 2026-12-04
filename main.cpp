#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

// One particle has a position, velocity, acceleration, and mass.
struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Particle {
    Vec3 position;
    Vec3 velocity;
    Vec3 acceleration;
    double mass = 1.0;
};

const double PI = 3.141592653589793;

double random_number() {
    return static_cast<double>(std::rand()) / RAND_MAX;
}

double random_signed() {
    return 2.0 * random_number() - 1.0;
}

// Put the center of mass at the origin and remove its overall motion.
void center_particles(std::vector<Particle>& particles) {
    double total_mass = 0.0;
    Vec3 center_position;
    Vec3 center_velocity;

    for (int i = 0; i < static_cast<int>(particles.size()); i++) {
        double mass = particles[i].mass;
        total_mass += mass;
        center_position.x += mass * particles[i].position.x;
        center_position.y += mass * particles[i].position.y;
        center_position.z += mass * particles[i].position.z;
        center_velocity.x += mass * particles[i].velocity.x;
        center_velocity.y += mass * particles[i].velocity.y;
        center_velocity.z += mass * particles[i].velocity.z;
    }

    for (int i = 0; i < static_cast<int>(particles.size()); i++) {
        particles[i].position.x -= center_position.x / total_mass;
        particles[i].position.y -= center_position.y / total_mass;
        particles[i].position.z -= center_position.z / total_mass;
        particles[i].velocity.x -= center_velocity.x / total_mass;
        particles[i].velocity.y -= center_velocity.y / total_mass;
        particles[i].velocity.z -= center_velocity.z / total_mass;
    }
}

void make_particles(std::vector<Particle>& particles, const std::string& preset,
                    double softening) {
    int count = static_cast<int>(particles.size());

    if (preset == "binary") {
        if (count != 2) {
            throw std::runtime_error("Binary needs exactly 2 particles");
        }
        double speed = 0.5 / std::pow(1.0 + softening * softening, 0.75);
        particles[0].mass = 0.5;
        particles[1].mass = 0.5;
        particles[0].position.x = -0.5;
        particles[1].position.x = 0.5;
        particles[0].velocity.y = -speed;
        particles[1].velocity.y = speed;
    } else if (preset == "disk") {
        particles[0].mass = 1.0;
        for (int i = 1; i < count; i++) {
            double radius = 0.75 + 1.25 * random_number();
            double angle = 2.0 * PI * random_number();
            double z = 0.02 * radius * random_signed();
            double r2 = radius * radius + z * z + softening * softening;
            double speed = radius / std::pow(r2, 0.75);

            particles[i].position.x = radius * std::cos(angle);
            particles[i].position.y = radius * std::sin(angle);
            particles[i].position.z = z;
            particles[i].velocity.x = -speed * std::sin(angle);
            particles[i].velocity.y = speed * std::cos(angle);
            particles[i].mass = 0.01 / (count - 1);
        }
        center_particles(particles);
    } else if (preset == "cluster") {
        for (int i = 0; i < count; i++) {
            double x, y, z;
            do {
                x = random_signed();
                y = random_signed();
                z = random_signed();
            } while (x * x + y * y + z * z > 1.0);

            particles[i].position.x = x;
            particles[i].position.y = y;
            particles[i].position.z = z;
            particles[i].velocity.x = 0.15 * random_signed();
            particles[i].velocity.y = 0.15 * random_signed();
            particles[i].velocity.z = 0.15 * random_signed();
            particles[i].mass = 1.0 / count;
        }
        center_particles(particles);
    } else {
        throw std::runtime_error("Preset must be binary, disk, or cluster");
    }
}

// G = 1. Each particle receives gravity from every other particle.
void calculate_accelerations_cpu(std::vector<Particle>& particles, double softening) {
    int count = static_cast<int>(particles.size());

    for (int i = 0; i < count; i++) {
        particles[i].acceleration = Vec3{};
        for (int j = 0; j < count; j++) {
            if (i == j) {
                continue; // A particle does not pull on itself.
            }

            double dx = particles[j].position.x - particles[i].position.x;
            double dy = particles[j].position.y - particles[i].position.y;
            double dz = particles[j].position.z - particles[i].position.z;
            double distance2 = dx * dx + dy * dy + dz * dz
                               + softening * softening;
            if (distance2 == 0.0) {
                throw std::runtime_error("Overlapping particles need positive softening");
            }

            // a_i = sum m_j * (r_j - r_i) / (distance2)^(3/2)
            double factor = particles[j].mass /
                            (distance2 * std::sqrt(distance2));
            particles[i].acceleration.x += dx * factor;
            particles[i].acceleration.y += dy * factor;
            particles[i].acceleration.z += dz * factor;
        }
    }
}

#ifdef __CUDACC__
// CUDA runs this function once per GPU thread. Thread i handles particle i.
__global__ void gravity_kernel(Particle* particles, int count, double softening) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }

    double ax = 0.0, ay = 0.0, az = 0.0;
    for (int j = 0; j < count; j++) {
        if (i == j) {
            continue;
        }

        double dx = particles[j].position.x - particles[i].position.x;
        double dy = particles[j].position.y - particles[i].position.y;
        double dz = particles[j].position.z - particles[i].position.z;
        double distance2 = dx * dx + dy * dy + dz * dz
                           + softening * softening;
        double factor = particles[j].mass / (distance2 * sqrt(distance2));
        ax += dx * factor;
        ay += dy * factor;
        az += dz * factor;
    }

    particles[i].acceleration.x = ax;
    particles[i].acceleration.y = ay;
    particles[i].acceleration.z = az;
}

void check_cuda(cudaError_t result, const char* action) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(result));
    }
}

void calculate_accelerations_cuda(std::vector<Particle>& particles,
                                  double softening, Particle* gpu_particles) {
    int count = static_cast<int>(particles.size());
    std::size_t bytes = particles.size() * sizeof(Particle);

    // Copy current positions and masses to the GPU.
    check_cuda(cudaMemcpy(gpu_particles, particles.data(), bytes,
                          cudaMemcpyHostToDevice), "Copy to GPU failed");

    int threads_per_block = 256;
    int blocks = (count + threads_per_block - 1) / threads_per_block;
    gravity_kernel<<<blocks, threads_per_block>>>(gpu_particles, count, softening);
    check_cuda(cudaGetLastError(), "GPU kernel launch failed");
    check_cuda(cudaDeviceSynchronize(), "GPU calculation failed");

    // Copy the new accelerations back with the particle data.
    check_cuda(cudaMemcpy(particles.data(), gpu_particles, bytes,
                          cudaMemcpyDeviceToHost), "Copy from GPU failed");
}
#endif

void calculate_accelerations(std::vector<Particle>& particles, double softening,
                             const std::string& backend, Particle* gpu_particles) {
    if (backend == "cpu") {
        calculate_accelerations_cpu(particles, softening);
    }
#ifdef __CUDACC__
    else {
        calculate_accelerations_cuda(particles, softening, gpu_particles);
    }
#else
    (void)gpu_particles;
#endif
}

// Kick, drift, recalculate gravity, kick.
void leapfrog_step(std::vector<Particle>& particles, double dt, double softening,
                   const std::string& backend, Particle* gpu_particles) {
    for (int i = 0; i < static_cast<int>(particles.size()); i++) {
        Particle& p = particles[i];
        p.velocity.x += 0.5 * dt * p.acceleration.x;
        p.velocity.y += 0.5 * dt * p.acceleration.y;
        p.velocity.z += 0.5 * dt * p.acceleration.z;

        p.position.x += dt * p.velocity.x;
        p.position.y += dt * p.velocity.y;
        p.position.z += dt * p.velocity.z;
    }

    calculate_accelerations(particles, softening, backend, gpu_particles);

    for (int i = 0; i < static_cast<int>(particles.size()); i++) {
        Particle& p = particles[i];
        p.velocity.x += 0.5 * dt * p.acceleration.x;
        p.velocity.y += 0.5 * dt * p.acceleration.y;
        p.velocity.z += 0.5 * dt * p.acceleration.z;
    }
}

void save_sample(const std::vector<Particle>& particles, int step, double dt,
                 double softening, std::ofstream& trajectories,
                 std::ofstream& diagnostics) {
    double kinetic = 0.0;
    double potential = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;
    double lx = 0.0, ly = 0.0, lz = 0.0;
    double time = step * dt;
    int count = static_cast<int>(particles.size());

    for (int i = 0; i < count; i++) {
        const Particle& p = particles[i];
        if (!std::isfinite(p.position.x) || !std::isfinite(p.position.y) ||
            !std::isfinite(p.position.z) || !std::isfinite(p.velocity.x) ||
            !std::isfinite(p.velocity.y) || !std::isfinite(p.velocity.z) ||
            !std::isfinite(p.acceleration.x) || !std::isfinite(p.acceleration.y) ||
            !std::isfinite(p.acceleration.z)) {
            throw std::runtime_error("Simulation became non-finite; try a smaller dt");
        }

        trajectories << step << ',' << time << ',' << i << ',' << p.mass << ','
                     << p.position.x << ',' << p.position.y << ',' << p.position.z << ','
                     << p.velocity.x << ',' << p.velocity.y << ',' << p.velocity.z << ','
                     << p.acceleration.x << ',' << p.acceleration.y << ','
                     << p.acceleration.z << '\n';

        kinetic += 0.5 * p.mass *
                   (p.velocity.x * p.velocity.x + p.velocity.y * p.velocity.y +
                    p.velocity.z * p.velocity.z);
        px += p.mass * p.velocity.x;
        py += p.mass * p.velocity.y;
        pz += p.mass * p.velocity.z;
        lx += p.mass * (p.position.y * p.velocity.z - p.position.z * p.velocity.y);
        ly += p.mass * (p.position.z * p.velocity.x - p.position.x * p.velocity.z);
        lz += p.mass * (p.position.x * p.velocity.y - p.position.y * p.velocity.x);

        // j starts at i + 1 so each pair is counted once.
        for (int j = i + 1; j < count; j++) {
            double dx = particles[j].position.x - p.position.x;
            double dy = particles[j].position.y - p.position.y;
            double dz = particles[j].position.z - p.position.z;
            double distance2 = dx * dx + dy * dy + dz * dz
                               + softening * softening;
            potential -= p.mass * particles[j].mass / std::sqrt(distance2);
        }
    }

    diagnostics << step << ',' << time << ',' << kinetic << ',' << potential << ','
                << kinetic + potential << ',' << px << ',' << py << ',' << pz << ','
                << lx << ',' << ly << ',' << lz << '\n';
}

int main(int argc, char* argv[]) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--help") {
            std::cout << "Usage: ./nbody [backend] [preset] [particles] [steps] [dt] "
                         "[softening] [output_folder]\n"
                         "Backends: cpu, cuda (CUDA build only)\n"
                         "Presets: binary, disk, cluster\n";
            return 0;
        }
        if (argc > 8) {
            throw std::runtime_error("Too many arguments; run ./nbody --help");
        }

        std::string backend = argc > 1 ? argv[1] : "cpu";
        std::string preset = argc > 2 ? argv[2] : "binary";
        int count = argc > 3 ? std::stoi(argv[3]) : (preset == "binary" ? 2 : 64);
        int steps = argc > 4 ? std::stoi(argv[4]) : 4000;
        double dt = argc > 5 ? std::stod(argv[5]) : 0.002;
        double softening = argc > 6 ? std::stod(argv[6]) : 0.01;
        std::string folder = argc > 7 ? argv[7] : "outputs/" + backend + "_" + preset;
        const int output_interval = 10;

        if (backend != "cpu" && backend != "cuda") {
            throw std::runtime_error("Backend must be cpu or cuda");
        }
#ifndef __CUDACC__
        if (backend == "cuda") {
            throw std::runtime_error("CUDA needs the nvcc build; see README.md");
        }
#endif
        if (count < 2 || steps < 0 || !std::isfinite(dt) || dt <= 0.0 ||
            !std::isfinite(softening) || softening <= 0.0 || folder.empty()) {
            throw std::runtime_error("Invalid arguments; run ./nbody --help");
        }

        std::srand(42); // Same initial positions each time on this system.
        std::vector<Particle> particles(count);
        make_particles(particles, preset, softening);

        Particle* gpu_particles = nullptr;
#ifdef __CUDACC__
        if (backend == "cuda") {
            check_cuda(cudaMalloc(&gpu_particles, count * sizeof(Particle)),
                       "GPU memory allocation failed");
        }
#endif
        calculate_accelerations(particles, softening, backend, gpu_particles);

        std::filesystem::create_directories(folder);
        std::ofstream trajectories(folder + "/trajectories.csv");
        std::ofstream diagnostics(folder + "/diagnostics.csv");
        if (!trajectories || !diagnostics) {
            throw std::runtime_error("Could not open output files");
        }
        trajectories << std::setprecision(17);
        diagnostics << std::setprecision(17);
        trajectories << "step,time,id,mass,x,y,z,vx,vy,vz,ax,ay,az\n";
        diagnostics << "step,time,kinetic,potential,total_energy,px,py,pz,lx,ly,lz\n";

        for (int step = 0; step <= steps; step++) {
            if (step == 0 || step % output_interval == 0 || step == steps) {
                save_sample(particles, step, dt, softening, trajectories, diagnostics);
            }
            if (step < steps) {
                leapfrog_step(particles, dt, softening, backend, gpu_particles);
            }
        }

#ifdef __CUDACC__
        if (gpu_particles != nullptr) {
            check_cuda(cudaFree(gpu_particles), "GPU memory release failed");
        }
#endif
        std::cout << "Finished " << backend << " " << preset << " simulation with " << count
                  << " particles and " << steps << " steps.\n"
                  << "Saved trajectories.csv and diagnostics.csv in " << folder << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
