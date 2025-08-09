#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define N 500              // Grid size (N x N)
#define STEPS 500          // Number of iterations
#define ALPHA 0.01         // Thermal diffusivity
#define DT 0.1             // Time step
#define DX 1.0             // Space step

// Use double for better precision in scientific calculations
double grid[N][N];
double new_grid[N][N];

void initialize() {
    // Initialize grid with a hot spot in the center
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            grid[i][j] = 0.0;
        }
    }
    grid[N/2][N/2] = 100000.0;
}

// Compute new grid using finite difference
void update() {
    double r = ALPHA * DT / (DX * DX);
    
    for (int i = 1; i < N - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            new_grid[i][j] = grid[i][j] + r *
                (grid[i+1][j] + grid[i-1][j] + grid[i][j+1] + grid[i][j-1] - 4.0 * grid[i][j]);
        }
    }

    // Copy new_grid to grid
    // This loop is correct but we can make it more efficient
    for (int i = 1; i < N - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            grid[i][j] = new_grid[i][j];
        }
    }
}

// Calculate total heat in grid
double calculate_total_heat() {
    double total = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            total += grid[i][j];
        }
    }
    return total;
}

// Save grid to CSV for visualization
void save_grid_to_csv(const char *filename) {
    FILE *fp = fopen(filename, "w");
    if (!fp) {
        perror("Failed to open file");
        return;
    }
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            fprintf(fp, "%.4f", grid[i][j]);
            if (j < N - 1) fprintf(fp, ",");
        }
        fprintf(fp, "\n");
    }
    fclose(fp);
}

int main() {
    // --- IMPORTANT: Stability Check ---
    double stability_criterion = ALPHA * DT / (DX * DX);
    if (stability_criterion > 0.25) {
        printf("Stability condition (r <= 0.25) not met. r = %.4f\n", stability_criterion);
        printf("Simulation may be unstable. Exiting.\n");
        return 1;
    }

    clock_t start = clock();

    initialize();
    
    double initial_heat = calculate_total_heat();

    for (int t = 0; t < STEPS; t++) {
        update();
    }

    double final_heat = calculate_total_heat();
    double conservation_percentage = (final_heat / initial_heat) * 100.0;
    
    clock_t end = clock();
    double elapsed = (double)(end - start) / CLOCKS_PER_SEC;

    // --- Post-processing and Debugging Output ---
    printf("\n--- Serial Simulation Results ---\n");
    printf("Elapsed time        : %f seconds\n", elapsed);
    printf("Grid size           : %d x %d\n", N, N);
    printf("Number of steps     : %d\n", STEPS);
    printf("Initial total heat  : %.4f\n", initial_heat);
    printf("Final total heat    : %.4f\n", final_heat);
    printf("Heat conservation   : %.2f%%\n", conservation_percentage);

    // --- Debug Print of Center Region ---
    // This is the key part to prove heat is diffusing
    printf("\n--- Center grid values after simulation ---\n");
    for (int i = N/2 - 2; i <= N/2 + 2; i++) {
        for (int j = N/2 - 2; j <= N/2 + 2; j++) {
            printf("%.4f ", grid[i][j]);
        }
        printf("\n");
    }

    // --- Save results to file ---
    save_grid_to_csv("heat_output_serial.csv");
    printf("\nFinal grid saved to heat_output_serial.csv\n");

    return 0;
}

// Compile with: gcc -o heat_serial heat_serial.c -lm
// Run with: ./heat_serial
// This code simulates heat diffusion on a 2D grid using a simple explicit method.
// It initializes a grid with a hot spot and iteratively updates the temperature values.
// The simulation runs for a specified number of steps and measures the elapsed time.
// The grid is updated using the finite difference method for heat diffusion.
