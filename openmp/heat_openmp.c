#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <math.h>

#define N 500            // Grid size (N x N)
#define STEPS 500        // Number of time steps
#define ALPHA 0.01       // Thermal diffusivity constant
#define DT 0.1           // Time step
#define DX 1.0           // Space step
#define DY 1.0           // Space step

// Use global arrays for shared memory
double grid[N][N];
double new_grid[N][N];

// Initializes the grid with a hot spot at the center
void initialize() {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            grid[i][j] = 0.0;
        }
    }
    // Set a high heat value at the center to make diffusion more visible
    grid[N/2][N/2] = 100000.0;
}

// Updates the grid using the finite difference method with OpenMP
void update() {
    double r = ALPHA * DT / (DX * DX);

    // Update new_grid values in parallel
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < N - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            new_grid[i][j] = grid[i][j] + r * (
                (grid[i+1][j] - 2.0 * grid[i][j] + grid[i-1][j]) +
                (grid[i][j+1] - 2.0 * grid[i][j] + grid[i][j-1])
            );
        }
    }

    // Swap buffers (copy new_grid to grid) in parallel
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < N - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            grid[i][j] = new_grid[i][j];
        }
    }
}

// Calculates the total heat in the grid using OpenMP reduction
double calculate_total_heat() {
    double total = 0.0;
    #pragma omp parallel for collapse(2) reduction(+:total)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            total += grid[i][j];
        }
    }
    return total;
}

// Saves the final grid state to a CSV file
void save_grid_to_file(const char *filename) {
    FILE *fp = fopen(filename, "w");
    if (!fp) {
        perror("Error opening file");
        return;
    }

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            fprintf(fp, "%.4f", grid[i][j]);
            if (j < N - 1) {
                fprintf(fp, ",");
            }
        }
        fprintf(fp, "\n");
    }
    fclose(fp);
}

int main() {
    // --- Stability Check ---
    double stability_criterion = ALPHA * DT / (DX * DX);
    if (stability_criterion > 0.25) {
        printf("Stability condition (r <= 0.25) not met. r = %.4f\n", stability_criterion);
        printf("Simulation may be unstable. Exiting.\n");
        return 1;
    }

    initialize();

    double initial_heat = calculate_total_heat();

    double start_time = omp_get_wtime();

    for (int t = 0; t < STEPS; t++) {
        update();
    }

    double end_time = omp_get_wtime();
    double elapsed = end_time - start_time;

    double final_heat = calculate_total_heat();
    double conservation_percentage = (final_heat / initial_heat) * 100.0;
    
    // --- Post-processing and Debugging Output ---
    printf("\n--- OpenMP Simulation Results ---\n");
    printf("Elapsed time        : %f seconds\n", elapsed);
    printf("Number of threads   : %d\n", omp_get_max_threads());
    printf("Grid size           : %d x %d\n", N, N);
    printf("Number of steps     : %d\n", STEPS);
    printf("Initial total heat  : %.4f\n", initial_heat);
    printf("Final total heat    : %.4f\n", final_heat);
    printf("Heat conservation   : %.2f%%\n", conservation_percentage);

    // --- Debug Print of Center Region ---
    printf("\n--- Center grid values after simulation ---\n");
    for (int i = N/2 - 2; i <= N/2 + 2; i++) {
        for (int j = N/2 - 2; j <= N/2 + 2; j++) {
            printf("%.4f ", grid[i][j]);
        }
        printf("\n");
    }

    // --- Save results to file ---
    save_grid_to_file("heat_output_openmp.csv");
    printf("\nFinal grid saved to heat_output_openmp.csv\n");

    return 0;
}
// Compile with: gcc -fopenmp heat_openmp.c -o heat_openmp
// Run with: ./heat_openmp
// This code simulates heat diffusion on a 2D grid using OpenMP for parallelization.
// The grid is initialized with a heat source at the center, and the simulation runs for a specified number of time steps.
// The update function computes the new temperature values based on the heat diffusion equation.
// The grid is updated in parallel using OpenMP directives to speed up the computation.
// The program measures the elapsed time for the simulation and prints it to the console.
// The grid size and number of steps can be adjusted by changing the N and STEPS constants.
