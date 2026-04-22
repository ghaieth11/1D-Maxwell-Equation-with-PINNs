import deepxde as dde
import numpy as np
import config

def get_maxwell_data():
    """Prépare la géométrie, l'EDP, les conditions et la solution exacte pour DeepXDE."""
    
    # 1. Géométrie spatio-temporelle (x in [0, 1], t in [0, T_scaled])
    geom = dde.geometry.Interval(0, config.L)
    timedomain = dde.geometry.TimeDomain(0, config.T_scaled)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    # 2. Équations de Maxwell 1D
    def pde(x, y):
        # y[:, 0:1] est E, y[:, 1:2] est H
        # x[:, 0:1] est x, x[:, 1:2] est t
        E, H = y[:, 0:1], y[:, 1:2]
        dE_t = dde.grad.jacobian(y, x, i=0, j=1)
        dE_x = dde.grad.jacobian(y, x, i=0, j=0)
        dH_t = dde.grad.jacobian(y, x, i=1, j=1)
        dH_x = dde.grad.jacobian(y, x, i=1, j=0)
        
        eq_E = config.epsilon_r * dE_t - dH_x
        eq_H = config.mu_r * dH_t - dE_x
        return [eq_E, eq_H]

    # 3. Solution Analytique
    def analytical_solution(x):
        # x[:, 0] = espace, x[:, 1] = temps mis à l'échelle
        pos = x[:, 0:1]
        time = x[:, 1:2]
        E_a = np.sin(config.m * np.pi * pos) * np.cos(config.omega * time)
        H_a = np.cos(config.m * np.pi * pos) * np.sin(config.omega * time)
        return np.hstack((E_a, H_a))

    # 4. Conditions aux Limites (Bords métalliques E = 0)
    def boundary_x(x, on_boundary):
        return on_boundary and (np.isclose(x[0], 0) or np.isclose(x[0], config.L))
    
    bc_E = dde.icbc.DirichletBC(geomtime, lambda x: 0, boundary_x, component=0)

    # 5. Conditions Initiales (t = 0)
    ic_E = dde.icbc.IC(geomtime, lambda x: np.sin(config.m * np.pi * x[:, 0:1]), lambda _, on_initial: on_initial, component=0)
    ic_H = dde.icbc.IC(geomtime, lambda x: np.zeros_like(x[:, 0:1]), lambda _, on_initial: on_initial, component=1)

    # 6. Assemblage des données
    data = dde.data.TimePDE(
        geomtime,
        pde,
        [bc_E, ic_E, ic_H],
        num_domain=config.NUM_DOMAIN,
        num_boundary=config.NUM_BOUNDARY,
        num_initial=config.NUM_INITIAL,
        num_test=config.NUM_TEST,
        solution=analytical_solution,
    )
    return data, analytical_solution