# 📊 Stratégie et Répartition des Données (Data Splits)

Ce document explique en détail comment les données d'entraînement et de test sont gérées et réparties pour chacun des modèles d'Intelligence Artificielle de notre Microservice AVC (V3.1).

---

## 1. Modèle CNN : AVC Hémorragique (Dataset 2)
**Source :** [Kaggle - Intracranial Brain Hemorrhage CT Images](https://www.kaggle.com/datasets/afridirahman/intracranial-brain-hemorrhage-ct-images)

Ce dataset est fourni par Kaggle avec une séparation **physique et stricte** sur le disque dur.
*   **Structure sur le disque :**
    *   `data/AVC Hémorragique/Original/Train/`
    *   `data/AVC Hémorragique/Original/Test/`
*   **Phase d'Entraînement (`train_cnn_hemorrhage.py`) :** Le script charge *uniquement* le dossier `Train`. Ensuite, PyTorch effectue un sous-découpage dynamique (`random_split`) de 80/20 sur ce dossier `Train` pour avoir une courbe de validation et appliquer l'*Early Stopping* (arrêt prématuré si le modèle n'apprend plus).
*   **Phase de Test (`evaluate_all.py`) :** Le script charge *strictement* le dossier `Test`, garantissant qu'aucune image d'entraînement ne se retrouve dans les statistiques de performance.

---

## 2. Modèle CNN : AVC Ischémique (Dataset 1)
**Source :** [Kaggle - Brain Stroke CT Image Dataset](https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset)

Contrairement au précédent, ce dataset Kaggle est fourni dans un seul grand dossier (contenant `Normal/` et `Stroke/`), sans dossiers "Train" ou "Test".
*   **Séparation Dynamique (PyTorch) :** Plutôt que de déplacer les fichiers manuellement, la séparation se fait dans la mémoire vive par le code.
*   **Lors de l'entraînement (`train_cnn_ischemic.py`) :** Le script charge toutes les images du dossier. Il utilise ensuite la fonction mathématique `random_split(dataset, [0.8, 0.2])` de PyTorch.
    *   **80%** des images sont choisies aléatoirement pour apprendre (Train).
    *   **20%** sont mises de côté pour évaluer et valider le modèle (Validation/Test).
*   *Note : À chaque fois que le script est lancé, la répartition aléatoire est différente, ce qui est très pratique pour éviter le sur-apprentissage (overfitting).*

---

## 3. Modèle CNN : Multi-classes (Ischémique + Hémorragique + Normal)
Ce modèle fusionne les datasets 1 et 2 pour classifier un scanner en 3 catégories.
*   **Lors de l'entraînement (`train_cnn_multiclass.py`) :** Le script fusionne en mémoire l'intégralité du dataset Ischémique et *uniquement* le dossier `Train` du dataset Hémorragique. Ensuite, un `random_split(80/20)` est appliqué sur l'ensemble pour l'apprentissage.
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
