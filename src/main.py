import deepxde as dde
import numpy as np
import matplotlib.pyplot as plt
import os
import time


# --- Configuration Globale ---
dde.config.set_random_seed(42)
os.makedirs("../results", exist_ok=True)
LR = 1e-4
EPOCHS = 20000

def evaluate_errors(model, exact_sol_func, t_start, t_end, L, m, prob_id=1, alpha=10, x_g=3):
    """Calcule l'erreur moyenne absolue pour E et H séparément sur une grille spatio-temporelle."""
    t = np.linspace(t_start, t_end, 100)
    x = np.linspace(0, L, 100)
    T_grid, X_grid = np.meshgrid(t, x)
    X_eval = np.column_stack((X_grid.ravel(), T_grid.ravel()))
    
    Y_pred = model.predict(X_eval)
    
    if prob_id == 1:
        Y_exact = exact_sol_func(X_eval)
    else:
        # Solution exacte manuelle pour le Problème 2
        pos_exact = (X_eval[:, 0] - X_eval[:, 1] - x_g) % L
        pos_exact = np.where(pos_exact > L/2, pos_exact - L, pos_exact)
        pos_exact = np.where(pos_exact < -L/2, pos_exact + L, pos_exact)
        E_exact = np.exp(-alpha * pos_exact**2)
        H_exact = -E_exact
        Y_exact = np.column_stack((E_exact, H_exact))
        
    error_E = np.mean(np.abs(Y_exact[:, 0] - Y_pred[:, 0]))
    error_H = np.mean(np.abs(Y_exact[:, 1] - Y_pred[:, 1]))
    return error_E, error_H

def train_and_evaluate(prob_id, m=1, net_layers=[2, 50, 50, 2], pts_fact=1.0, generate_plot=False):
    """Génère les données, entraîne le modèle et retourne les erreurs."""
    L = 1.0 if prob_id == 1 else 6.0
    T_scaled = (2.0 / m) if prob_id == 1 else 4.0
    
    geom = dde.geometry.Interval(0, L)
    timedomain = dde.geometry.TimeDomain(0, T_scaled)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    def pde(x, y):
        dE_t = dde.grad.jacobian(y, x, i=0, j=1)
        dE_x = dde.grad.jacobian(y, x, i=0, j=0)
        dH_t = dde.grad.jacobian(y, x, i=1, j=1)
        dH_x = dde.grad.jacobian(y, x, i=1, j=0)
        return [dE_t - dH_x, dH_t - dE_x]

    if prob_id == 1:
        omega = m * np.pi
        def exact_sol(x):
            E_a = np.sin(m * np.pi * x[:, 0:1]) * np.cos(omega * x[:, 1:2])
            H_a = np.cos(m * np.pi * x[:, 0:1]) * np.sin(omega * x[:, 1:2])
            return np.hstack((E_a, H_a))
            
        bc = dde.icbc.DirichletBC(geomtime, lambda x: 0, lambda x, on_b: on_b and (np.isclose(x[0], 0) or np.isclose(x[0], L)), component=0)
        ic_E = dde.icbc.IC(geomtime, lambda x: np.sin(m * np.pi * x[:, 0:1]), lambda _, on_i: on_i, component=0)
        ic_H = dde.icbc.IC(geomtime, lambda x: np.zeros_like(x[:, 0:1]), lambda _, on_i: on_i, component=1)
        data = dde.data.TimePDE(geomtime, pde, [bc, ic_E, ic_H], num_domain=int(2500*pts_fact), num_boundary=int(100*pts_fact), num_initial=int(200*pts_fact), solution=exact_sol)
    
    else:
        alpha, x_g = 10.0, 3.0
        bc_E = dde.icbc.PeriodicBC(geomtime, 0, lambda x, on_b: on_b, component=0)
        bc_H = dde.icbc.PeriodicBC(geomtime, 0, lambda x, on_b: on_b, component=1)
        ic_E = dde.icbc.IC(geomtime, lambda x: np.exp(-alpha*(x[:,0:1]-x_g)**2), lambda _, on_i: on_i, component=0)
        ic_H = dde.icbc.IC(geomtime, lambda x: -np.exp(-alpha*(x[:,0:1]-x_g)**2), lambda _, on_i: on_i, component=1)
        data = dde.data.TimePDE(geomtime, pde, [bc_E, bc_H, ic_E, ic_H], num_domain=int(3000*pts_fact), num_boundary=int(200*pts_fact), num_initial=int(200*pts_fact))
        exact_sol = None

    net = dde.nn.FNN(net_layers, "tanh", "Glorot uniform")
    model = dde.Model(data, net)
    model.compile("adam", lr=LR)
    
    # Entraînement silencieux
    model.train(iterations=EPOCHS, display_every=EPOCHS) 
    
    # --- CORRECTION ICI : Dessin conditionnel des graphes ---
    if generate_plot:
        print(f"Génération des graphiques In/Out Domain pour Problème {prob_id} (m={m})...")
        if prob_id == 1:
            plot_prob1_in_out(model, m=m)
        elif prob_id == 2:
            plot_prob2_in_out(model, T_entrainement=T_scaled)
    # --------------------------------------------------------

    # Évaluation : Convergence (in-domain) et Divergence (out-domain, t in [T, 2T])
    err_E_in, err_H_in = evaluate_errors(model, exact_sol, 0, T_scaled, L, m, prob_id)
    err_E_out, err_H_out = evaluate_errors(model, exact_sol, T_scaled, 2*T_scaled, L, m, prob_id)
    
    return err_E_in, err_H_in, err_E_out, err_H_out

def main():
    print("=== DÉBUT DE L'ÉTUDE COMPLÈTE ===")
    
    # 1. RECHERCHE DE L'ARCHITECTURE OPTIMALE (Sur Prob 1, m=1)
    print("\n--- 1. Recherche de l'architecture optimale ---")
    architectures = [[2, 30, 30, 2], [2, 50, 50, 50, 2], [2, 70, 70, 70, 2]]
    arch_labels = ["2x30", "3x50", "3x70"]
    arch_errors = []
    
    for arch in architectures:
        print(f"Entraînement de l'architecture {arch}...")
        e_in, h_in, _, _ = train_and_evaluate(prob_id=1, m=1, net_layers=arch)
        arch_errors.append(e_in + h_in)
        
    optimal_arch = architectures[np.argmin(arch_errors)]
    print(f"-> Architecture optimale retenue : {optimal_arch}")

    # 2. ÉTUDE CONVERGENCE/DIVERGENCE - PROBLÈME 1 (Modes m=1, 2, 3)
    print("\n--- 2. Étude Prob 1 : Modes m=1, 2, 3 ---")
    m_values = [1, 2, 3]
    points_factors = [0.5, 1.0, 1.5]
    
    for m in m_values:
        errs_E_in, errs_H_in, errs_E_out, errs_H_out = [], [], [], []
        pts_list = []
        print(f"  Mode m={m}")
        for fact in points_factors:
            pts = int(2500 * fact)
            pts_list.append(pts)
            
            # On ne génère les belles figures In/Out que pour la meilleure densité (fact == 1.5)
            # pour ne pas écraser les fichiers et gagner du temps !
            make_plots = (fact == points_factors[-1]) 
            
            e_in, h_in, e_out, h_out = train_and_evaluate(1, m, optimal_arch, fact, generate_plot=make_plots)
            
            errs_E_in.append(e_in); errs_H_in.append(h_in)
            errs_E_out.append(e_out); errs_H_out.append(h_out)
            
        # Graphes d'erreur pour ce mode
        plt.figure(figsize=(10, 5))
        plt.plot(pts_list, errs_E_in, 'b-o', label='Convergence E (In-domain)')
        plt.plot(pts_list, errs_H_in, 'c-s', label='Convergence H (In-domain)')
        plt.plot(pts_list, errs_E_out, 'r--o', label='Divergence E (Out-domain)')
        plt.plot(pts_list, errs_H_out, 'm--s', label='Divergence H (Out-domain)')
        plt.yscale('log')
        plt.title(f"Problème 1 (m={m}) : Erreur en fonction du nombre de points")
        plt.xlabel("Points de collocation (Domaine)")
        plt.ylabel("Erreur Moyenne Absolue (Log)")
        plt.legend()
        plt.grid(True, ls="--")
        plt.savefig(f"../results/conv_div_prob1_m{m}.png", dpi=300)
        plt.close()

    # 3. ÉTUDE CONVERGENCE/DIVERGENCE - PROBLÈME 2
    print("\n--- 3. Étude Prob 2 : Propagation Impulsion ---")
    errs_E_in, errs_H_in, errs_E_out, errs_H_out = [], [], [], []
    pts_list = []
    
    for fact in points_factors:
        pts = int(3000 * fact)
        pts_list.append(pts)
        
        make_plots = (fact == points_factors[-1])
        
        e_in, h_in, e_out, h_out = train_and_evaluate(2, 1, optimal_arch, fact, generate_plot=make_plots)
        errs_E_in.append(e_in); errs_H_in.append(h_in)
        errs_E_out.append(e_out); errs_H_out.append(h_out)
        
    plt.figure(figsize=(10, 5))
    plt.plot(pts_list, errs_E_in, 'b-o', label='Convergence E')
    plt.plot(pts_list, errs_H_in, 'c-s', label='Convergence H')
    plt.plot(pts_list, errs_E_out, 'r--o', label='Divergence E')
    plt.plot(pts_list, errs_H_out, 'm--s', label='Divergence H')
    plt.yscale('log')
    plt.title("Problème 2 : Erreur en fonction du nombre de points")
    plt.xlabel("Points de collocation (Domaine)")
    plt.ylabel("Erreur Moyenne Absolue (Log)")
    plt.legend()
    plt.grid(True, ls="--")
    plt.savefig("../results/conv_div_prob2.png", dpi=300)
    plt.close()

    print("\n=== ÉTUDE TERMINÉE. Tous les graphes sont sauvegardés dans /results/ ===")

if __name__ == "__main__":
    main()