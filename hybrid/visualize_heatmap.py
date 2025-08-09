import numpy as np
import matplotlib.pyplot as plt

def plot_heatmap(filename, title):
    grid = np.loadtxt(filename, delimiter=',')
    plt.imshow(grid, cmap='hot', interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    plt.savefig("heatmap.png")

plot_heatmap('../serial/heat_output_serial.csv', 'Serial Heatmap')
plot_heatmap('../openmp/heat_output_openmp.csv', 'OpenMP Heatmap')
plot_heatmap('../mpi/heat_output_mpi.csv', 'MPI Heatmap')
plot_heatmap('../hybrid/heat_output_hybrid.csv', 'Hybrid Heatmap')
