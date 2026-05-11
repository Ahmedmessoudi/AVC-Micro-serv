# 📄 Rapport Académique : Architecture et Configuration des Modèles IA

Ce document présente en détail la conception architecturale, la configuration des hyperparamètres, et les stratégies d'optimisation mathématique des modèles d'Intelligence Artificielle développés pour le microservice de détection multimodale des Accidents Vasculaires Cérébraux (AVC).

---

## 1. Modèle de Vision par Ordinateur (CNN)

L'analyse des scanners cérébraux (CT Scans) repose sur un réseau de neurones convolutif (CNN) basé sur l'architecture **EfficientNet-B0**. Ce choix est justifié par l'excellent compromis de cette architecture entre précision de prédiction et efficience calculatoire (idéal pour une inférence sur CPU).

### 1.1. Architecture et Topologie du Réseau
*   **Backbone (Extracteur de caractéristiques)** : `efficientnet_b0` pré-entraîné sur *ImageNet*. 
    *   *Structure interne :* Succession de blocs **MBConv** (Mobile Inverted Bottleneck Convolution) avec Squeeze-and-Excitation (SE) pour forcer le réseau à se concentrer sur les caractéristiques spatiales les plus pertinentes (ex: asymétrie hémisphérique, hypodensité).
    *   *Dimension de sortie du backbone :* Vecteur de dimension 1280 (`num_features = 1280`).
*   **Tête de Classification (Classification Head)** : 
    Afin d'adapter le réseau à notre tâche médicale spécifique (et d'alléger le traitement CPU), le classificateur final de l'EfficientNet a été remplacé par une structure linéaire simplifiée :
    1.  **Couche de Régularisation** : `nn.Dropout(p=0.4)` pour inhiber aléatoirement 40% des neurones lors de l'entraînement et prévenir le sur-apprentissage (overfitting).
    2.  **Couche Linéaire Complètement Connectée (Dense)** : `nn.Linear(in_features=1280, out_features=num_classes)`. 
    *(Où `num_classes` est égal à 2 pour l'entraînement binaire, et à 3 pour le modèle final utilisé par l'API).*

### 1.2. Stratégie d'Entraînement et Optimisation (Transfer Learning)
Pour accélérer la convergence temporelle sur environnement matériel restreint (CPU) :
*   **Congélation des Poids (Layer Freezing)** : 100% des paramètres du bloc *Backbone* sont gelés (`requires_grad = False`). Le gradient descendant ne met à jour que les paramètres mathématiques de la *Tête de Classification* finale.
*   **Optimiseur** : **AdamW** (Adaptive Moment Estimation with Weight Decay), avec un taux d'apprentissage de base (`lr`) de $5 \times 10^{-5}$ et une pénalité de norme L2 (Weight Decay) de $10^{-4}$.
*   **Fonction de Perte (Loss Function)** : **CrossEntropyLoss** pondérée. 
    *   *Atténuation du déséquilibre :* Les poids de la fonction de perte sont calculés dynamiquement via la fréquence inverse des classes $\left( w_c = \frac{N_{total}}{C \times N_c} \right)$ pour pénaliser plus fortement les erreurs sur la classe minoritaire (Stroke).
*   **Scheduler** : `ReduceLROnPlateau` (mode="min", factor=0.5, patience=3). Le taux d'apprentissage est divisé par 2 si la perte de validation stagne pendant 3 époques.

---

## 2. Modèle Tabulaire de Risque Clinique (Risk Scorer)

Le calcul du risque physiologique s'appuie sur des données tabulaires (âge, IMC, glycémie, tabagisme) via l'algorithme d'ensemble **XGBoost (Extreme Gradient Boosting)**.

### 2.1. Prétraitement et Balancement des Données
Le dataset médical brut souffre d'un déséquilibre de classe massif (très peu d'AVC par rapport aux patients sains).
*   **Technique de Sur-échantillonnage (SMOTE)** : L'algorithme *Synthetic Minority Over-sampling Technique* a été appliqué **exclusivement sur le jeu d'entraînement** (pour éviter la fuite de données vers le jeu de test). Il crée synthétiquement des vecteurs de patients atteints d'AVC par interpolation linéaire dans l'espace des descripteurs avec leurs k-plus proches voisins.
*   **Normalisation** : `StandardScaler` pour centrer-réduire les variables continues (moyenne de 0, écart-type de 1).

### 2.2. Paramétrage de XGBoost
*   **Arbres de Décision** : `n_estimators = 100` (100 arbres séquentiels).
*   **Profondeur Maximale** : `max_depth = 4` pour capturer les interactions non-linéaires complexes entre les facteurs de risque, sans tomber dans le sur-apprentissage des données synthétiques.
*   **Taux d'apprentissage (Shrinkage)** : `learning_rate = 0.05`.
*   **Métrique d'évaluation interne** : `logloss` (Perte Logarithmique).

---

## 3. Vision Language Model (VLM) pour la lecture de Rapports

L'extraction automatisée des entités biomédicales à partir de documents PDF ou d'images de bilans sanguins est réalisée par **Qwen2-VL-2B-Instruct** (créé par Alibaba Cloud).

### 3.1. Architecture du VLM
Ce modèle multimodal massif comprend 2 milliards de paramètres. Il repose sur une architecture de type *Transformer* :
*   **Encodeur Visuel** : Transforme les patchs de pixels de l'image du document en vecteurs d'intégration latente (Embeddings).
*   **Modèle de Langage (LLM)** : Utilise ces embeddings visuels concaténés au prompt textuel ("Extrais le sexe, l'âge, l'IMC...") via un mécanisme d'Attention Multi-Têtes (Multi-Head Attention) pour générer une réponse textuelle formatée.

### 3.2. Intégration Logicielle (Lazy-Loading)
En raison de son importante empreinte en mémoire vive (RAM de ~4.5 Go), le système implémente un patron de conception *Lazy-Loading* couplé à un pattern *Singleton*. Le graphe de calcul du VLM n'est instancié dans la mémoire de l'API (via la librairie `transformers`) qu'au moment précis de la première requête HTTP contenant une image de rapport médical. Le modèle opère en inférence directe **Zero-Shot** (aucun fine-tuning local), exploitant ses capacités cognitives générales acquises lors de son pré-entraînement massif.
