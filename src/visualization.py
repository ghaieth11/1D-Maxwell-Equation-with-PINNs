import matplotlib.pyplot as plt
import numpy as np
import config
import os

# Configuration professionnelle de matplotlib
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.figsize": (8, 5),
    "axes.grid": True,
    "grid.alpha": 0.5,
    "grid.linestyle": "--"
})

def plot_training_loss(losshistory, save_path="results/loss.png"):
    """Génère un graphe de l'évolution de la fonction de perte (loss)."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    loss_train = np.array(losshistory.loss_train)
    steps = np.array(losshistory.steps)
    
    plt.figure()
    plt.plot(steps, loss_train.sum(axis=1), label="Train Loss Totale", color="tab:blue")
    plt.yscale("log")
    plt.xlabel("Époques")
    plt.ylabel("Loss (MSE)")
    plt.title("Convergence de l'entraînement du PINN")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_extrapolation(model, exact_sol_func, x_val=0.25, time_multiplier=3, save_path="results/extrapolation.png"):
    """
    Compare la prédiction et la solution exacte sur plusieurs périodes.
    Met en évidence visuellement la zone de divergence (hors entraînement).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    t_max = config.T_scaled * time_multiplier
    t = np.linspace(0, t_max, 500)
    X_pred = np.vstack((np.ones_like(t) * x_val, t)).T
    
    Y_exact = exact_sol_func(X_pred)
    Y_pred = model.predict(X_pred)
    
    plt.figure(figsize=(10, 5))
    
    # Trace E exact et E prédit
    plt.plot(t, Y_exact[:, 0], 'k--', alpha=0.7, label="E Analytique")
    plt.plot(t, Y_pred[:, 0], 'r-', alpha=0.8, label="E Prédit (PINN)")
    
    # Zone grisée pour le domaine d'entraînement
    plt.axvspan(0, config.T_scaled, color='gray', alpha=0.2, label="Domaine d'entraînement")
    plt.axvline(x=config.T_scaled, color='red', linestyle=':', linewidth=2)
    plt.text(config.T_scaled + 0.05, 0.8, "Début de l'extrapolation\n(Divergence potentielle)", color='darkred')
    
    plt.xlabel("Temps mis à l'échelle ($t$)")
    plt.ylabel("Amplitude du Champ Électrique ($E$)")
    plt.title(f"Évaluation du PINN et Extrapolation Temporelle ($x={x_val}$)")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    


def plot_prob1_in_out(model, m):
    """
    Génère le graphe In-Domain vs Out-of-Domain pour le Problème 1.
    À appeler avec votre modèle DÉJÀ entraîné.
    """
    T_scaled = 2.0 / m
    omega = m * np.pi
    
    # On évalue sur le double du temps pour bien voir la divergence
    t_eval = np.linspace(0, 2 * T_scaled, 400)
    x_eval = np.ones_like(t_eval) * 0.25 # Coupe spatiale à x = 0.25
    X_pred = np.column_stack((x_eval, t_eval))
    
    # Prédiction du modèle existant
    Y_pred = model.predict(X_pred)
    
    # Solution analytique exacte
    E_exact = np.sin(m * np.pi * x_eval) * np.cos(omega * t_eval)
    H_exact = np.cos(m * np.pi * x_eval) * np.sin(omega * t_eval)
    
    plt.figure(figsize=(10, 5))
    
    # Trace des champs exacts vs prédits
    plt.plot(t_eval, E_exact, 'k--', label="E exact", linewidth=2)
    plt.plot(t_eval, Y_pred[:, 0], 'r-', alpha=0.8, label="E PINN", linewidth=1.5)
    
    plt.plot(t_eval, H_exact, 'gray', linestyle=':', label="H exact", linewidth=2)
    plt.plot(t_eval, Y_pred[:, 1], 'b-', alpha=0.8, label="H PINN", linewidth=1.5)
    
    # Délimitation visuelle In-Domain / Out-of-Domain
    plt.axvspan(0, T_scaled, color='green', alpha=0.1, label="In-Domain (Apprentissage)")
    plt.axvspan(T_scaled, 2*T_scaled, color='red', alpha=0.05, label="Out-of-Domain (Divergence)")
    plt.axvline(x=T_scaled, color='red', linestyle='-', linewidth=2)
    
    plt.title(f"Problème 1 (m={m}) : Généralisation temporelle (x=0.25)")
    plt.xlabel("Temps t")
    plt.ylabel("Amplitude des champs")
    plt.legend(loc="upper right", ncol=2, fontsize=9)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"results/in_out_prob1_m{m}.png", dpi=300)
    plt.close()
    print(f"Graphe généré : results/in_out_prob1_m{m}.png")

def plot_prob2_in_out(model_prob2, T_entrainement=4.0):
    """
    Génère le graphe In-Domain vs Out-of-Domain pour le Problème 2.
    Compare un instant t pendant l'entraînement et un instant t après.
    """
    L = 6.0
    alpha = 10.0
    x_g = 3.0
    x_eval = np.linspace(0, L, 500)
    
    # On choisit un temps In-Domain (ex: t=2.0) et un temps Out-of-Domain (ex: t=5.0)
    times_to_plot = [2.0, T_entrainement + 1.0] 
    titles = ["In-Domain (t=2.0)", f"Out-of-Domain (t={T_entrainement + 1.0})"]
    colors_bg = ['#e6ffe6', '#ffe6e6'] # Vert clair, Rouge clair
    
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    
    for i, t in enumerate(times_to_plot):
        t_eval = np.ones_like(x_eval) * t
        X_pred = np.column_stack((x_eval, t_eval))
        
        # Prédiction
        Y_pred = model_prob2.predict(X_pred)
        
        # Exacte
        pos = (x_eval - t - x_g) % L
        pos = np.where(pos > L/2, pos - L, pos)
        pos = np.where(pos < -L/2, pos + L, pos)
        E_exact = np.exp(-alpha * pos**2)
        
        axs[i].set_facecolor(colors_bg[i])
        axs[i].plot(x_eval, E_exact, 'k--', label="E exact", linewidth=2)
        axs[i].plot(x_eval, Y_pred[:, 0], 'r-', alpha=0.8, label="E PINN", linewidth=2)
        
        axs[i].set_title(titles[i])
        axs[i].set_xlabel("Position x")
        axs[i].grid(True, linestyle='--', alpha=0.6)
        axs[i].legend()

    axs[0].set_ylabel("Amplitude du champ E")
    plt.suptitle("Problème 2 : Suivi de l'impulsion (In-Domain vs Out-of-Domain)", fontsize=14)
    plt.tight_layout()
    plt.savefig("results/in_out_prob2.png", dpi=300)
    plt.close()
    print("Graphe généré : results/in_out_prob2.png")
