# Lab Réseaux de Neurones - Rétropropagation

Ce lab explore l'impact des hyperparamètres sur l'apprentissage d'un réseau de neurones à travers le problème XOR.

## Le Problème XOR

| Entrée | Sortie |
|--------|--------|
| [0,0]  | 0      |
| [0,1]  | 1      |
| [1,0]  | 1      |
| [1,1]  | 0      |

## Les Fichiers

### 1. `retropNbreNeurones.py`
**Objectif**: Tester l'effet du nombre de neurones dans la couche cachée.

- Teste: 4, 8, 12, 16, 20, 24, 28, 32 neurones
- Alpha fixe: 10
- Génère un graphique de l'erreur selon le nombre de neurones

### 2. `retropropagationAlpha.py`
**Objectif**: Tester l'effet du taux d'apprentissage (alpha).

- Teste: 0.001, 0.01, 0.1, 1, 10, 100, 1000
- Neurones fixes: 4
- Montre qu'un alpha trop petit = apprentissage lent, trop grand = divergence

### 3. `retropropagationCouches.py`
**Objectif**: Combiner les deux concepts précédents.

- Teste: différents alpha avec 32 neurones
- Montre comment l'alpha optimal change avec la taille du réseau

## Concepts Clés

| Terme | Description |
|-------|-------------|
| **Sigmoid** | Fonction d'activation qui compresse les valeurs entre 0 et 1 |
| **Synapse** | Les poids qui connectent les neurones |
| **Alpha** | Taux d'apprentissage - contrôle la taille des ajustements |
| **Rétropropagation** | Algorithme qui ajuste les poids en fonction de l'erreur |

## Exécution

```bash
python retropNbreNeurones.py
python retropropagationAlpha.py
python retropropagationCouches.py
```
