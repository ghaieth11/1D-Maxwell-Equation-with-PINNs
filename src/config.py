import numpy as np


L = 1.0               # Longueur de la cavité (domaine spatial)
epsilon_r = 1.0       # Permittivité électrique relative
mu_r = 1.0            # Perméabilité magnétique relative
m = 1                 # Indice du mode
c0 = 3e8              # Vitesse de la lumière (m/s)
omega = m * np.pi

# La période spatiale (temps mis à l'échelle)
T_scaled = 2.0 / m    

# --- Hyperparamètres du Réseau (PINN) ---
# 3 couches cachées de 70 neurones
NET_LAYERS = [2, 70, 70, 70, 2] 
ACTIVATION = "tanh"
INITIALIZER = "Glorot uniform"

LEARNING_RATE = 1e-4
ITERATIONS = 20000

# --- Configuration de l'entraînement ---
# Facteur pour augmenter/réduire la densité des points d'entraînement
PTS_FACT = 1.0  
NUM_DOMAIN = int(2540 * PTS_FACT)
NUM_BOUNDARY = int(80 * PTS_FACT)
NUM_INITIAL = int(160 * PTS_FACT)
NUM_TEST = 2540