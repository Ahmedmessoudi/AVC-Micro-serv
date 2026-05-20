# 📊 Stratégie et Répartition des Données (Data Splits)

Ce document explique en détail comment les données d'entraînement et de test sont gérées et réparties pour chacun des modèles d'Intelligence Artificielle de notre Microservice AVC (V3.1).

---

## 1. Modèle CNN : AVC Hémorragique (Dataset 2)
**Source :** [Kaggle - Intracranial Brain Hemorrhage CT Images](https://www.kaggle.com/datasets/afridirahman/intracranial-brain-hemorrhage-ct-images)

Ce dataset est fourni par Kaggle avec une séparation **physique et stricte** sur le disque dur.
*   **Structure sur le disque :**
    *   `data/AVC Hémorragique/Original/Train/`
    *   `data/AVC Hémorragique/Original/Test/`
*   **Phase d'Entraînement (`train_cnn_hemorrhage.py`) :** Le script charge *uniquement* le dossier `Train`. Une séparation **stratifiée** 80/20 est appliquée via `train_test_split(..., stratify=labels)` pour obtenir un jeu de validation interne. Un **WeightedRandomSampler** est utilisé pour équilibrer les classes pendant l'entraînement.
*   **Phase de Test (`evaluate_all.py`) :** Le script charge *strictement* le dossier `Test`, garantissant qu'aucune image d'entraînement ne se retrouve dans les statistiques de performance.

---

## 2. Modèle CNN : AVC Ischémique (Dataset 1)
**Source :** [Kaggle - Brain Stroke CT Image Dataset](https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset)

Contrairement au précédent, ce dataset Kaggle est fourni dans un seul grand dossier (contenant `Normal/` et `Stroke/`), sans dossiers "Train" ou "Test".
*   **Séparation Dynamique (Scikit-Learn) :** La séparation se fait en mémoire via `train_test_split(..., stratify=labels)`.
*   **Lors de l'entraînement (`train_cnn_ischemic.py`) :** Le script charge toutes les images du dossier, puis crée un split **stratifié** 80/20.
    *   **80%** des images sont utilisées pour apprendre (Train).
    *   **20%** sont mises de côté pour évaluer et valider le modèle (Validation).
*   **Équilibrage** : Un **WeightedRandomSampler** pondère les classes dans le DataLoader d'entraînement.

---

## 3. Modèle CNN : Multi-classes (Ischémique + Hémorragique + Normal)
Ce modèle fusionne les datasets 1 et 2 pour classifier un scanner en 3 catégories.
*   **Lors de l'entraînement (`train_cnn_multiclass.py`) :** Le script fusionne en mémoire l'intégralité du dataset Ischémique et *uniquement* le dossier `Train` du dataset Hémorragique. Les images **Normal** sont plafonnées à 900 échantillons pour limiter le déséquilibre. Une séparation **stratifiée** 80/20 est ensuite appliquée pour l'apprentissage.
*   **Attention (Fuite de données) :** Puisque le dataset Ischémique n'a pas de dossier "Test" physique, l'évaluation de ce modèle fusionné (`evaluate_all.py`) re-teste le modèle sur certaines images ischémiques qu'il a déjà vues. **Si ce modèle devait passer en production clinique stricte, il faudrait créer un script pour séparer manuellement le dataset ischémique en dossiers physiques Train/Test sur le disque.**

---

## 4. Modèle Tabulaire : Risk Scorer XGBoost (Dataset 3)
**Source :** [Kaggle - Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

Il s'agit d'un fichier CSV contenant des données cliniques (âge, IMC, glycémie, etc.).
*   **Séparation par Scikit-Learn :** La séparation est effectuée dynamiquement dans le script `train_risk_model.py`.
*   Nous utilisons la fonction `train_test_split(X, y, test_size=0.2, stratify=y)` :
    *   **Train (80%) :** Utilisé pour entraîner XGBoost. Un algorithme appelé **SMOTE** est appliqué *uniquement* sur ces 80% pour créer de fausses données d'AVC afin d'équilibrer les classes (puisqu'il y a très peu de malades dans le dataset).
    *   **Test (20%) :** Les 20% restants (données réelles) sont testés à la fin pour calculer le F1-Score et la matrice de confusion.

---

## 5. Modèle VLM : Qwen2-VL (Hugging Face)
Ce modèle est utilisé pour lire les PDF et les images de bilans sanguins.
*   **Zéro Entraînement Local (Zero-Shot) :** Ce modèle est un gigantesque réseau de neurones pré-entraîné par Alibaba sur des milliards d'images et de textes.
*   **Stratégie :** Il n'y a **aucune donnée d'entraînement ni de test en local**. Le modèle est utilisé tel quel en "Zero-Shot". Nous lui donnons un "Prompt" (une instruction) et l'image du bilan sanguin, et il a la capacité naturelle d'extraire les textes médicaux grâce à sa connaissance générale acquise lors de sa création.
