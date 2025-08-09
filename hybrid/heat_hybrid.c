#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>
#include <math.h>
#include <string.h> // For memcpy

#define N 500           // Grid size (N x N)
#define STEPS 500       // Number of time steps
#define ALPHA 0.01
#define DX 1.0
#define DY 1.0
#define DT 0.1

// Function prototype for write_csv
void write_csv(double *full_grid, const char* filename, int grid_size);

// Function to allocate a 2D grid
double **allocate_grid(int rows) {
    double **grid = malloc(rows * sizeof(double *));
    if (!grid) {
        perror("Failed to allocate grid rows");
        return NULL;
    }
    for (int i = 0; i < rows; i++) {
        grid[i] = calloc(N, sizeof(double));
        if (!grid[i]) {
            perror("Failed to allocate grid columns");
            for (int j = 0; j < i; j++) free(grid[j]);
            free(grid);
            return NULL;
        }
    }
    return grid;
}

// Initializes the local grid
void initialize(double **grid, int local_rows, int rank, int size) {
    int global_row_offset = rank * (N / size);
    for (int i = 1; i < local_rows - 1; i++) {
        for (int j = 0; j < N; j++) {
            int global_i = global_row_offset + i - 1;
            if (global_i == N / 2 && j == N / 2) {
                grid[i][j] = 100000.0;
            } else {
                grid[i][j] = 0.0;
            }
        }
    }
}

// Exchanges boundary rows with neighboring processes
void exchange_boundaries(double **grid, int local_rows, int rank, int size) {
    MPI_Status status;
    if (rank > 0) {
        MPI_Send(grid[1], N, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD);
    }
    if (rank < size - 1) {
        MPI_Recv(grid[local_rows - 1], N, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, &status);
    }
    if (rank < size - 1) {
        MPI_Send(grid[local_rows - 2], N, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD);
    }
    if (rank > 0) {
        MPI_Recv(grid[0], N, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, &status);
    }
}

// Updates the local grid using OpenMP parallelization
void update(double **grid, double **new_grid, int local_rows) {
    double r = ALPHA * DT / (DX * DX);
    
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < local_rows - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            new_grid[i][j] = grid[i][j] + r * (
                (grid[i+1][j] - 2.0 * grid[i][j] + grid[i-1][j]) +
                (grid[i][j+1] - 2.0 * grid[i][j] + grid[i][j-1])
            );
        }
    }

    // Copy updated values back
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < local_rows - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            grid[i][j] = new_grid[i][j];
        }
    }
}

// Calculates the total heat in the local grid using OpenMP reduction
double calculate_local_heat(double **grid, int local_rows) {
    double sum = 0.0;
    #pragma omp parallel for collapse(2) reduction(+:sum)
    for (int i = 1; i < local_rows - 1; i++) {
        for (int j = 0; j < N; j++) {
            sum += grid[i][j];
        }
    }
    return sum;
}

// Function for rank 0 to write the full grid to a CSV file
void write_csv(double *full_grid, const char* filename, int grid_size) {
    FILE *fp = fopen(filename, "w");
    if (!fp) {
        perror("Error opening file");
        return;
    }
    for (int i = 0; i < grid_size; i++) {
        for (int j = 0; j < grid_size; j++) {
            fprintf(fp, "%.4f", full_grid[i * grid_size + j]);
            if (j < grid_size - 1) {
                fprintf(fp, ",");
            }
        }
        fprintf(fp, "\n");
    }
    fclose(fp);
}

int main(int argc, char *argv[]) {
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // --- Stability Check ---
    double stability_criterion = ALPHA * DT / (DX * DX);
    if (stability_criterion > 0.25) {
        if (rank == 0) {
            fprintf(stderr, "Stability condition (r <= 0.25) not met. r = %.4f\n", stability_criterion);
            fprintf(stderr, "Simulation may be unstable. Exiting.\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    
    if (N % size != 0) {
        if (rank == 0) {
            fprintf(stderr, "Grid size N must be divisible by number of processes.\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int local_rows = N / size + 2; // include ghost rows
    double **grid = allocate_grid(local_rows);
    double **new_grid = allocate_grid(local_rows);

    initialize(grid, local_rows, rank, size);

    double local_initial = calculate_local_heat(grid, local_rows);
    double global_initial;
    MPI_Reduce(&local_initial, &global_initial, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    for (int t = 0; t < STEPS; t++) {
        exchange_boundaries(grid, local_rows, rank, size);
        update(grid, new_grid, local_rows);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = MPI_Wtime();

    double local_final = calculate_local_heat(grid, local_rows);
    double global_final;
    MPI_Reduce(&local_final, &global_final, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("\n--- Hybrid MPI + OpenMP Simulation Results ---\n");
        printf("Elapsed time        : %f seconds\n", end_time - start_time);
        printf("Number of processes : %d\n", size);
        printf("Number of threads   : %d\n", omp_get_max_threads());
        printf("Grid size           : %d x %d\n", N, N);
        printf("Number of steps     : %d\n", STEPS);
        printf("Initial total heat  : %.4f\n", global_initial);
        printf("Final total heat    : %.4f\n", global_final);
        printf("Heat conservation   : %.2f%%\n", (global_final / global_initial) * 100.0);
    }

    // --- Gather all data to Rank 0 for CSV output ---
    double *full_grid_1d = NULL;
    double *local_data = malloc((local_rows - 2) * N * sizeof(double));
    for (int i = 0; i < local_rows - 2; i++) {
        memcpy(&local_data[i * N], grid[i + 1], N * sizeof(double));
    }

    int *recvcounts = NULL;
    int *displs = NULL;

    if (rank == 0) {
        full_grid_1d = malloc(N * N * sizeof(double));
        recvcounts = malloc(size * sizeof(int));
        displs = malloc(size * sizeof(int));
        for (int i = 0; i < size; i++) {
            recvcounts[i] = (N / size) * N;
            displs[i] = i * (N / size) * N;
        }
    }
    
    MPI_Gatherv(local_data, (local_rows - 2) * N, MPI_DOUBLE,
                full_grid_1d, recvcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
    free(local_data);

    if (rank == 0) {
        // --- Debug Print of Center Region ---
        printf("\n--- Center grid values after simulation ---\n");
        int offset = (N/2 - 2) * N + (N/2 - 2);
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 5; j++) {
                printf("%.4f ", full_grid_1d[offset + i*N + j]);
            }
            printf("\n");
        }

        // Write the gathered data to a CSV file
        write_csv(full_grid_1d, "heat_output_hybrid.csv", N);
        printf("\nFinal grid saved to heat_output_hybrid.csv\n");

        free(full_grid_1d);
        free(recvcounts);
        free(displs);
    }

    for (int i = 0; i < local_rows; i++) {
        free(grid[i]);
        free(new_grid[i]);
    }
    free(grid);
    free(new_grid);

    MPI_Finalize();
    return 0;
}

// Compile with: mpicc -fopenmp heat_hybrid.c -o heat_hybrid
//Define the the number of threads for OpenMP
// export OMP_NUM_THREADS=<num_threads>
// Example: export OMP_NUM_THREADS=2
// Run with: mpirun --oversubscribe -np <num_processes> ./heat_hybrid
// Example: mpirun --oversubscribe -np 2 ./heat_hybrid
// Note: Ensure that the number of processes divides N evenly for proper grid distribution.
// The grid is divided among processes, each handling a portion of the rows.
// This code combines MPI for distributed memory parallelism and OpenMP for shared memory parallelism.
// It simulates heat diffusion on a 2D grid, distributing the grid across multiple processes
// and using OpenMP to parallelize the computation within each process.
// The grid is updated using the finite difference method for heat diffusion, and boundary exchanges   
