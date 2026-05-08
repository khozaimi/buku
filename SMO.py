import numpy as np
import random
import math
import time

class SpiderMonkeyOptimization:
    def __init__(self, obj_func, lb, ub, dim, pop_size, max_iter, acc_err=1e-6):
        self.obj_func = obj_func
        self.lb = lb
        self.ub = ub
        self.dim = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.acc_err = acc_err

        # Inisialisasi populasi
        self.positions = np.zeros((pop_size, dim))
        self.fitness = np.zeros(pop_size)
        self.obj_values = np.zeros(pop_size)

        # Global best
        self.global_best = None
        self.global_best_score = float("inf")

        # Parameter SMO
        self.cr = 0.1
        self.max_groups = 5
        self.groups = 1

    # ================= Fitness ================= #
    def calculate_fitness(self, value):
        if value >= 0:
            return 1 / (value + 1)
        else:
            return 1 + abs(value)

    # ================= Initialization ================= #
    def initialize(self):
        for i in range(self.pop_size):
            for j in range(self.dim):
                if isinstance(self.ub, (int, float)):
                    self.positions[i, j] = random.random() * (self.ub - self.lb) + self.lb
                else:
                    self.positions[i, j] = random.random() * (self.ub[j] - self.lb[j]) + self.lb[j]

        # Evaluasi awal
        for i in range(self.pop_size):
            self.positions[i] = np.clip(self.positions[i], self.lb, self.ub)
            self.obj_values[i] = self.obj_func(self.positions[i])
            self.fitness[i] = self.calculate_fitness(self.obj_values[i])

        # Tentukan global best awal
        best_idx = np.argmin(self.obj_values)
        self.global_best = self.positions[best_idx].copy()
        self.global_best_score = self.obj_values[best_idx]

    # ================= Update Global ================= #
    def update_global_best(self):
        for i in range(self.pop_size):
            if self.obj_values[i] < self.global_best_score:
                self.global_best_score = self.obj_values[i]
                self.global_best = self.positions[i].copy()

    # ================= Local Update ================= #
    def local_phase(self):
        for i in range(self.pop_size):
            partner = random.randint(0, self.pop_size - 1)
            while partner == i:
                partner = random.randint(0, self.pop_size - 1)

            new_pos = self.positions[i].copy()

            for j in range(self.dim):
                if random.random() > self.cr:
                    new_pos[j] = (
                        self.positions[i, j]
                        + random.random() * (self.global_best[j] - self.positions[i, j])
                        + random.random() * (self.positions[partner, j] - self.positions[i, j])
                    )
            new_pos = np.clip(new_pos, self.lb, self.ub)
            new_val = self.obj_func(new_pos)
            new_fit = self.calculate_fitness(new_val)

            if new_fit > self.fitness[i]:
                self.positions[i] = new_pos
                self.obj_values[i] = new_val
                self.fitness[i] = new_fit

    # ================= Optimization ================= #
    def optimize(self):
        self.initialize()
        convergence = []

        for iteration in range(self.max_iter):
            # Local search
            self.local_phase()
            # Update global best
            self.update_global_best()
            # Simpan konvergensi
            convergence.append(self.global_best_score)
            # Update parameter adaptif
            self.cr += 0.4 / self.max_iter
            # Logging
            print(f"Iterasi {iteration+1} | Best = {self.global_best_score:.6f}")
            # Stop jika konvergen
            if self.global_best_score <= self.acc_err:
                break

        return self.global_best, self.global_best_score, convergence

# ================= Contoh Penggunaan ================= #
if __name__ == "__main__":
    # Fungsi objektif sederhana (Sphere function)
    def sphere(x):
        return np.sum(x**2)
    dim = 5
    lb = -10
    ub = 10

    smo = SpiderMonkeyOptimization(
        obj_func=sphere,
        lb=lb,
        ub=ub,
        dim=dim,
        pop_size=30,
        max_iter=50
    )
    best_pos, best_score, curve = smo.optimize()
    print("\nHasil Optimisasi:")
    print("Best Position:", best_pos)
    print("Best Score:", best_score)
