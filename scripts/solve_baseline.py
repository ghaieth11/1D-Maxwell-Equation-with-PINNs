import deepxde as dde
import numpy as np
import matplotlib.pyplot as plt
import os

# Création du dossier de résultats
os.makedirs("../results", exist_ok=True)

# Configuration commune
dde.config.set_random_seed(42)
net_structure = [2, 70, 70, 70, 2]
activation = "tanh"
initializer = "Glorot uniform"
lr = 1e-4
iterations = 20000

# ==========================================
# RÉSOLUTION DU PROBLÈME 1 (Mode m=1)
# ==========================================
print("--- Entraînement PINN : Problème 1 (m=1) ---")
L1, m, c0 = 1.0, 1, 3e8
omega = m * np.pi
T1 = 2.0 / m

geom1 = dde.geometry.Interval(0, L1)
timedomain1 = dde.geometry.TimeDomain(0, T1)
geomtime1 = dde.geometry.GeometryXTime(geom1, timedomain1)

def pde1(x, y):
    E, H = y[:, 0:1], y[:, 1:2]
    dE_t = dde.grad.jacobian(y, x, i=0, j=1)
    dE_x = dde.grad.jacobian(y, x, i=0, j=0)
    dH_t = dde.grad.jacobian(y, x, i=1, j=1)
    dH_x = dde.grad.jacobian(y, x, i=1, j=0)
    return [dE_t - dH_x, dH_t - dE_x] # epsilon_r = mu_r = 1

def exact_sol_1(x):
    pos, time = x[:, 0:1], x[:, 1:2]
    E_a = np.sin(m * np.pi * pos) * np.cos(omega * time)
    H_a = np.cos(m * np.pi * pos) * np.sin(omega * time)
    return np.hstack((E_a, H_a))

bc1 = dde.icbc.DirichletBC(geomtime1, lambda x: 0, lambda x, on_boundary: on_boundary and (np.isclose(x[0], 0) or np.isclose(x[0], L1)), component=0)
ic_E1 = dde.icbc.IC(geomtime1, lambda x: np.sin(m * np.pi * x[:, 0:1]), lambda _, on_initial: on_initial, component=0)
ic_H1 = dde.icbc.IC(geomtime1, lambda x: np.zeros_like(x[:, 0:1]), lambda _, on_initial: on_initial, component=1)

data1 = dde.data.TimePDE(geomtime1, pde1, [bc1, ic_E1, ic_H1], num_domain=2540, num_boundary=80, num_initial=160, solution=exact_sol_1)
net1 = dde.nn.FNN(net_structure, activation, initializer)
model1 = dde.Model(data1, net1)
model1.compile("adam", lr=lr)
model1.train(iterations=iterations)

# Visualisation Problème 1 (Espace-Temps : Coupe à x=0.25)
t_eval = np.linspace(0, T1, 200)
x_eval = np.ones_like(t_eval) * 0.25
X_pred = np.vstack((x_eval, t_eval)).T
Y_pred1 = model1.predict(X_pred)
Y_exact1 = exact_sol_1(X_pred)

plt.figure(figsize=(8, 5))
plt.plot(t_eval, Y_exact1[:, 0], 'k--', label="Exact E", linewidth=2)
plt.plot(t_eval, Y_pred1[:, 0], 'r-', alpha=0.7, label="PINN E", linewidth=2)
plt.title("Problème 1 : Prédiction vs Analytique (x=0.25)")
plt.xlabel("Temps t")
plt.ylabel("Amplitude du champ E")
plt.legend()
plt.grid(True, linestyle='--')
plt.savefig("../results/pinn_prob1_baseline.png", dpi=300)
plt.close()

# ==========================================
# RÉSOLUTION DU PROBLÈME 2 (Impulsion)
# ==========================================
print("\n--- Entraînement PINN : Problème 2 (Impulsion) ---")
L2, alpha, x_g, T2 = 6.0, 10.0, 3.0, 4.0

geom2 = dde.geometry.Interval(0, L2)
timedomain2 = dde.geometry.TimeDomain(0, T2)
geomtime2 = dde.geometry.GeometryXTime(geom2, timedomain2)

bc_E2 = dde.icbc.PeriodicBC(geomtime2, 0, lambda x, on_boundary: on_boundary, component=0)
bc_H2 = dde.icbc.PeriodicBC(geomtime2, 0, lambda x, on_boundary: on_boundary, component=1)
ic_E2 = dde.icbc.IC(geomtime2, lambda x: np.exp(-alpha * (x[:, 0:1] - x_g)**2), lambda _, on_initial: on_initial, component=0)
ic_H2 = dde.icbc.IC(geomtime2, lambda x: -np.exp(-alpha * (x[:, 0:1] - x_g)**2), lambda _, on_initial: on_initial, component=1)

data2 = dde.data.TimePDE(geomtime2, pde1, [bc_E2, bc_H2, ic_E2, ic_H2], num_domain=3000, num_boundary=200, num_initial=200)
net2 = dde.nn.FNN(net_structure, activation, initializer)
model2 = dde.Model(data2, net2)
model2.compile("adam", lr=lr)
model2.train(iterations=iterations)

# Visualisation Problème 2 (Capture à l'instant t=2.0)
x_eval2 = np.linspace(0, L2, 400)
t_eval2 = np.ones_like(x_eval2) * 2.0
X_pred2 = np.vstack((x_eval2, t_eval2)).T
Y_pred2 = model2.predict(X_pred2)

# Solution exacte du pulse à t=2.0
pos_exact = (x_eval2 - 2.0 - x_g) % L2
pos_exact = np.where(pos_exact > L2/2, pos_exact - L2, pos_exact)
pos_exact = np.where(pos_exact < -L2/2, pos_exact + L2, pos_exact)
Y_exact2 = np.exp(-alpha * pos_exact**2)

plt.figure(figsize=(8, 5))
plt.plot(x_eval2, Y_exact2, 'k--', label="Exact E (t=2.0)", linewidth=2)
plt.plot(x_eval2, Y_pred2[:, 0], 'b-', alpha=0.7, label="PINN E (t=2.0)", linewidth=2)
plt.title("Problème 2 : Propagation de l'impulsion (t=2.0)")
plt.xlabel("Position x")
plt.ylabel("Amplitude du champ E")
plt.legend()
plt.grid(True, linestyle='--')
plt.savefig("../results/pinn_prob2_baseline.png", dpi=300)
plt.close()

print("\nGénération des graphiques de base terminée dans 'results/'.")