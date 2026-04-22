# Résolution des équations de Maxwell 1D par PINNs

Ce projet vise à résoudre les équations de Maxwell dans un domaine 1D avec des murs parfaitement métalliques en utilisant des réseaux de neurones informés par la physique (Physics-Informed Neural Networks - PINNs) via la bibliothèque DeepXDE.

## Structure du projet
* `src/` : Code source principal (configuration, physique, visualisation).
* `scripts/` : Scripts d'automatisation pour les études de convergence et divergence.
* `results/` : Dossier généré automatiquement contenant les graphiques.
* `docs/` : Rapport LaTeX et ressources documentaires.

## Installation

1. **Créer un environnement virtuel (recommandé) :**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Sur Windows : venv\Scripts\activate

2. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt

## Utilisation
1. **Exécuter le script principal pour entraîner le PINN :**
   ```bash
   python src/main.py

   
2. **Exécuter les scripts d'étude de convergence :**
   ```bash
   python scripts/study_convergence.py