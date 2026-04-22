import sys
import os
import numpy as np
import deepxde as dde
import matplotlib.pyplot as plt

# Permet d'importer le module src depuis le dossier parent
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import config
from src.physics import get_maxwell_data

def evaluate_error(model, exact_sol_func, t_start, t_end, num_pts=1000):
    """Calcule l'erreur moyenne L2 sur une plage temporelle donnée."""
    t = np.linspace(t_start, t_end, int(np.sqrt(num_pts)))
    x = np.linspace(0, config.L, int(np.sqrt(num_pts)))
    T_grid, X_grid = np.meshgrid(t, x)
    
    X_eval = np.column_stack((X_grid.ravel(), T_grid.ravel()))
    Y_exact = exact_sol_func(X_eval)
    Y_pred = model.predict(X_eval)
    
    error = np.abs(Y_exact - Y_pred)
    return np.mean(error)

def main():
    print("--- Lancement de l'étude de Convergence et Divergence ---")
    dde.config.set_random_seed(42)
    
    # Facteurs multiplicatifs pour le nombre de points (ex: 0.25 * 2540 = 635 points)
    point_factors = [0.25, 0.5, 0.75, 1.0]
    num_points_list = []
    
    in_domain_errors = []
    out_domain_errors = []

    for fact in point_factors:
        # Mise à jour de la configuration
        config.PTS_FACT = fact
        config.NUM_DOMAIN = int(2540 * fact)
        config.NUM_BOUNDARY = int(80 * fact)
        config.NUM_INITIAL = int(160 * fact)
        
        num_points_list.append(config.NUM_DOMAIN)
        print(f"\nEntraînement avec {config.NUM_DOMAIN} points de domaine...")
        
        # Récupération des données avec la nouvelle densité
        data, exact_sol = get_maxwell_data()
        net = dde.nn.FNN(config.NET_LAYERS, config.ACTIVATION, config.INITIALIZER)
        model = dde.Model(data, net)
        
        # Entraînement plus court pour l'étude (à ajuster selon votre puissance de calcul)
        model.compile("adam", lr=config.LEARNING_RATE)
        model.train(iterations=10000, display_every=5000) 
        
        # Évaluation DANS le domaine (0 à T_scaled)
        err_in = evaluate_error(model, exact_sol, 0, config.T_scaled)
        in_domain_errors.append(err_in)
        
        # Évaluation HORS du domaine (T_scaled à 3*T_scaled) -> Divergence
        err_out = evaluate_error(model, exact_sol, config.T_scaled, 3 * config.T_scaled)
        out_domain_errors.append(err_out)
        
        print(f"-> Erreur In-Domain : {err_in:.4f} | Erreur Out-Domain : {err_out:.4f}")

    # Génération des graphiques professionnels
    os.makedirs("../results", exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    plt.plot(num_points_list, in_domain_errors, marker='o', color='tab:blue', label="Erreur Interne (Convergence)", linewidth=2)
    plt.plot(num_points_list, out_domain_errors, marker='s', color='tab:red', linestyle='--', label="Erreur Externe (Divergence)", linewidth=2)
    
    plt.yscale("log") # Échelle logarithmique très utile pour voir la convergence
    plt.xlabel("Nombre de points d'entraînement (Domaine)")
    plt.ylabel("Erreur Moyenne Absolue (Log Scale)")
    plt.title("Évolution des performances du PINN selon la densité du maillage")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("../results/convergence_study.png", dpi=300)
    print("\nÉtude terminée ! Graphique sauvegardé dans 'results/convergence_study.png'.")

if __name__ == "__main__":
    main()