# AI50 — Suivi des résultats PPO

**Projet :** Autonomous Truck-Trailer Maneuvering using Deep Reinforcement Learning  
**Algorithme :** Proximal Policy Optimization (PPO) — Stable-Baselines3  
**Environnement :** `TruckMDPEnv` / `gym-truck-backerupper`  
**Dernière mise à jour :** 16 décembre 2026

## 1. Bilan des manœuvres

| Manœuvre | Direction | Statut | Meilleur entraînement |
|---|---|---|---|
| Straight | Forward (+2.012 m/s) | ✅ Réussie | PPO baseline — 5k |
| Straight | Backward (−2.012 m/s) | ✅ Réussie | PPO baseline — 200k |
| Turn | Backward (−2.012 m/s) | ✅ Réussie | PPO Option A — 120k |
| Turn | Forward (+2.012 m/s) | ❌ Non réussie | PPO baseline — 50k |
| S-Curve | Forward (+2.012 m/s) | ❌ Non réussie | PPO baseline — 5k |
| S-Curve | Backward (−2.012 m/s) | ⏳ À entraîner | — |

**3 manœuvres sur 6 réussies avec PPO entraîné uniquement par Reinforcement Learning, sur les scénarios fixes évalués.**

---

## 2. Straight Forward — Réussie

**Configuration**
- Trajectoire : `(28, 0, 180°) → (−28, 0, 180°)`
- Vitesse : +2.012 m/s
- Entraînement : 5 000 timesteps (budget demandé)
- Algorithme : PPO standard
- Reward : MDP original

**Meilleurs résultats**
- Success rate : 100 % sur le scénario fixe
- Reward : +124.32
- Steps : 249
- Distance finale au but : 1.454 m
- Erreur finale d'orientation : 0.44°
- Erreur latérale moyenne : 0.025 m

**Checkpoint**
`ppo/runs/ppo_straight_forward_smoke_5k/best.zip`

**Conclusion :** PPO apprend rapidement à suivre une ligne droite en marche avant avec une excellente précision latérale.

---

## 3. Straight Backward — Réussie

**Configuration**
- Trajectoire : `(28, 0, 180°) → (−28, 0, 180°)`
- Vitesse : −2.012 m/s
- Entraînement : 200 000 timesteps
- Learning rate : 3e-4
- `n_steps` : 512
- `n_epochs` : 4
- Seed : 42
- Reward : MDP original

**Meilleurs résultats**
- Success rate : 100 % sur le scénario fixe
- Reward : +122.67
- Steps : 335
- Distance finale au but : 0.562 m
- Erreur finale d'orientation : 7.76°
- Erreur latérale moyenne : 0.390 m

**Checkpoint**
`ppo/runs/ppo_v2_straight_backward_200k/best.zip`

**Conclusion :** PPO réussit la marche arrière en ligne droite et maintient la remorque près de la trajectoire de référence.

---

## 4. Turn Backward — Réussie avec PPO seul

**Configuration**
- Trajectoire : `(28, −18, 180°) → (−8, 22, 90°)`
- Vitesse : −2.012 m/s
- Algorithme : PPO (Stable-Baselines3)
- Initialisation : aléatoire, sans modèle préentraîné
- Reward : MDP original
- Réseau : 256 × 256, activation ReLU
- Learning rate : 1e-4
- `n_steps` : 2048
- Batch size : 256
- `n_epochs` : 10
- `log_std_init` : −1.0
- Seed d'entraînement : 3
- Budget : 120 000 timesteps

**Résultats d'entraînement**
- 426 épisodes
- 49 épisodes réussis
- Taux de réussite global d'entraînement : 11.5 %
- Première réussite d'évaluation déterministe : 110k timesteps
- Meilleur checkpoint sélectionné : 110k timesteps

**Évaluation du meilleur checkpoint**
- Success rate : 100 % sur 3 répétitions du scénario fixe
- Reward : +94.54
- Steps : 460
- Distance finale au but : 0.594 m
- Distance au quai : 0.007 m
- Erreur finale d'orientation : 8.47°
- Erreur latérale moyenne : 1.029 m
- Variation moyenne du braquage : 0.0035 (normalisée)
- Cause de terminaison : `success`

**Checkpoints**
- Meilleur : `ppo/runs/ppo_turn_backward_option_a_120k/best.zip`
- Dernier : `ppo/runs/ppo_turn_backward_option_a_120k/last.zip`

**Données enregistrées**
- `params.json`
- `eval_history.csv`
- `train.monitor.csv`
- `best_diagnostics.csv`

**Conclusion :** après plusieurs expériences sans réussite, une configuration PPO avec un réseau plus large et des hyperparamètres adaptés a permis de résoudre le virage complet en marche arrière, sans DDPG ni imitation.

---

## 5. Expériences complémentaires

| Expérience | Résultat principal |
|---|---|
| PPO Turn Backward baseline — 200k | 0 % de réussite |
| PPO Turn Backward Reward V2 — 50k | 0 % |
| PPO Turn Backward Reward V3 — 50k | 0 % |
| PPO Turn Backward exploration élevée — 50k | 0 % |
| PPO Turn Forward baseline — 50k | 0 % |
| PPO Turn Forward à 1.0 m/s — 50k | 0 % |
| PPO S-Curve Forward — 5k | 0 % |
| PPO + BC sur Turn Backward | Échec, progression jusqu'à 60.55 m |
| PPO + BC + DAgger sur Turn Backward | Réussite, 451 steps, reward +114.07 |

**Important :** PPO + BC + DAgger est une expérience hybride d'imitation supervisée. Sa réussite ne doit pas être comptabilisée comme une réussite de PPO entraîné uniquement par RL.

---

## 6. Limites actuelles

- Les évaluations déterministes répétées sur une même configuration ne constituent pas des tests indépendants de généralisation.
- La robustesse aux perturbations initiales et aux autres seeds d'évaluation reste à mesurer.
- Les algorithmes PPO et DDPG doivent être comparés selon un protocole commun.
- L'erreur latérale moyenne du modèle `Turn Backward` peut encore être améliorée.
- La configuration PPO Option A modifie plusieurs hyperparamètres simultanément ; leur contribution individuelle n'est pas encore isolée.

## 7. Prochaines étapes

1. Vérifier la robustesse des trois manœuvres réussies.
2. Tester PPO Option A sur Turn Forward.
3. Entraîner PPO sur S-Curve Forward et Backward.
4. Comparer PPO et DDPG sur les mêmes critères : succès, reward, précision, stabilité et nombre de transitions.
5. Conserver les meilleurs checkpoints et métriques pour le rapport AI50.