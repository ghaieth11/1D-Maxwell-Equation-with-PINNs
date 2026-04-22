import numpy as np
import matplotlib.pyplot as plt
import os


os.makedirs("../results", exist_ok=True)

plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.6})

# ==========================================
# Problème 1 : Mode stationnaire en cavité
# ==========================================
x1 = np.linspace(0, 1, 500)
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

for i, m in enumerate([1, 2, 3]):
    T = 2.0 / m  # Période
    # On trace l'évolution sur une demi-période pour voir l'oscillation
    times = [0, T/8, T/4, 3*T/8, T/2] 
    
    for t in times:
        E = np.sin(m * np.pi * x1) * np.cos(m * np.pi * t)
        axs[i].plot(x1, E, label=f't={t:.2f}')
        
    axs[i].set_title(f'Mode m={m}')
    axs[i].set_xlabel('Position x')
    if i == 0:
        axs[i].set_ylabel('Amplitude E')
        axs[i].legend(loc='upper right')

plt.suptitle("Évolution temporelle du champ électrique $E(x,t)$ pour différents modes", fontsize=14, y=1.05)
plt.tight_layout()
plt.savefig("../results/exact_prob1.png", dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# Problème 2 : Propagation d'impulsion
# ==========================================
L = 6.0
alpha = 10.0
x_g = 3.0
x2 = np.linspace(0, L, 1000)

# Solution exacte d'une onde progressive E(x,t) = f(x-t)
def E_pulse(x, t):
    # Calcul de la position avec condition périodique (modulo L)
    pos = (x - t - x_g) % L
    # Recentrage pour appliquer la gaussienne correctement
    pos = np.where(pos > L/2, pos - L, pos)
    pos = np.where(pos < -L/2, pos + L, pos)
    return np.exp(-alpha * pos**2)

plt.figure(figsize=(8, 4.5))
for t in [0.0, 1.0, 2.0, 3.0]:
    plt.plot(x2, E_pulse(x2, t), label=f't={t:.1f}', linewidth=2)

plt.title("Propagation de l'impulsion gaussienne (Problème 2)")
plt.xlabel("Position x")
plt.ylabel("Amplitude E")
plt.legend()
plt.tight_layout()
plt.savefig("../results/exact_prob2.png", dpi=300)
plt.close()

print("Graphiques générés avec succès dans le dossier 'results/'.")