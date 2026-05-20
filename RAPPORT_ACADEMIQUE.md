# 📄 Rapport Académique : Architecture et Configuration des Modèles IA

Ce document présente en détail la conception architecturale, la configuration des hyperparamètres, et les stratégies d'optimisation mathématique des modèles d'Intelligence Artificielle développés pour le microservice de détection multimodale des Accidents Vasculaires Cérébraux (AVC).

---

## 1. Modèle de Vision par Ordinateur (CNN)

L'analyse des scanners cérébraux (CT Scans) repose sur un réseau de neurones convolutif (CNN) basé sur **EfficientNet-B2** (modèles binaires) et **EfficientNet-B3** (modèle triclasse). Ce choix améliore la capacité de séparation des classes tout en conservant une efficacité raisonnable. Les entrées sont normalisées au format **260x260**.

### 1.1. Architecture et Topologie du Réseau
*   **Backbone (Extracteur de caractéristiques)** : `efficientnet_b2` (binaires) et `efficientnet_b3` (triclasse), pré-entraînés sur *ImageNet*.
    *   *Structure interne :* Succession de blocs **MBConv** avec Squeeze-and-Excitation (SE) pour forcer le réseau à se concentrer sur les caractéristiques spatiales les plus pertinentes (ex: asymétrie hémisphérique, hypodensité).
    *   *Dimension de sortie du backbone :* Vecteur `num_features` dépendant du backbone (B2/B3).
*   **Tête de Classification (Classification Head)** :
    Le classificateur final de l'EfficientNet est remplacé par une tête profonde pour améliorer la séparation des classes :
    1.  `nn.BatchNorm1d(num_features)`
    2.  `nn.Dropout(p=0.45)`
    3.  `nn.Linear(num_features, 512)` + `nn.GELU()`
    4.  `nn.LayerNorm(512)` + `nn.Dropout(p=0.30)`
    5.  `nn.Linear(512, 256)` + `nn.GELU()`
    6.  `nn.Dropout(p=0.20)`
    7.  `nn.Linear(256, num_classes)`
    *(Où `num_classes` est égal à 2 pour l'entraînement binaire, et à 3 pour le modèle final utilisé par l'API).* 

### 1.2. Stratégie d'Entraînement et Optimisation (Transfer Learning)
La stratégie d'entraînement est organisée en **deux phases** pour stabiliser la convergence et limiter le sur-apprentissage :
*   **Phase 1 (tête seule)** : Les premiers blocs du backbone (par défaut 4) et le stem sont gelés. Seule la tête est entraînée avec un taux `lr1` (AdamW).
*   **Phase 2 (fine-tuning complet)** : Déblocage de tout le backbone. Le taux d'apprentissage est différencié : `lr2` pour la tête et `0.1 * lr2` pour le backbone.
*   **Warmup + Cosine Annealing** : warmup sur les premières époques, puis planification cosinus pour chaque phase.
*   **Fonction de Perte** : **Focal Loss** pondérée avec lissage d'étiquette (`label_smoothing`) et **boost** optionnel de la classe minoritaire.
*   **Mixup** : Activé en phase 2 pour renforcer la robustesse (mélange d'exemples).
*   **Équilibrage** : `WeightedRandomSampler` pour réduire l'impact du déséquilibre de classes.
*   **Early Stopping** : basé sur le F1 macro, avec patience configurable.

---

## 2. Modèle Tabulaire de Risque Clinique (Risk Scorer)

Le calcul du risque physiologique s'appuie sur des données tabulaires (âge, IMC, glycémie, tabagisme) via l'algorithme d'ensemble **XGBoost (Extreme Gradient Boosting)**.

### 2.1. Prétraitement et Balancement des Données
Le dataset médical brut souffre d'un déséquilibre de classe massif (très peu d'AVC par rapport aux patients sains).
*   **Technique de Sur-échantillonnage (SMOTE)** : L'algorithme *Synthetic Minority Over-sampling Technique* a été appliqué **exclusivement sur le jeu d'entraînement** (pour éviter la fuite de données vers le jeu de test). Il crée synthétiquement des vecteurs de patients atteints d'AVC par interpolation linéaire dans l'espace des descripteurs avec leurs k-plus proches voisins.
*   **Normalisation** : `StandardScaler` pour centrer-réduire les variables continues (moyenne de 0, écart-type de 1).

### 2.2. Paramétrage de XGBoost
*   **Sélection automatique** : Entraînement de **XGBoost**, **RandomForest** et **LogisticRegression**, puis sélection du meilleur modèle selon le F1-score.
*   **XGBoost (config)** : `n_estimators = 200`, `max_depth = 6`, `learning_rate = 0.1`, `scale_pos_weight` calculé sur le ratio de classes, métrique `logloss`.
*   **Artefact final** : Le meilleur modèle est enregistré sous `avc_risk_scorer_xgboost.pkl` (nom de fichier historique).

---

## 3. Vision Language Model (VLM) pour la lecture de Rapports

L'extraction automatisée des entités biomédicales à partir de documents PDF ou d'images de bilans sanguins est réalisée par **Qwen2-VL-2B-Instruct** (créé par Alibaba Cloud).

### 3.1. Architecture du VLM
Ce modèle multimodal massif comprend 2 milliards de paramètres. Il repose sur une architecture de type *Transformer* :
*   **Encodeur Visuel** : Transforme les patchs de pixels de l'image du document en vecteurs d'intégration latente (Embeddings).
*   **Modèle de Langage (LLM)** : Utilise ces embeddings visuels concaténés au prompt textuel ("Extrais le sexe, l'âge, l'IMC...") via un mécanisme d'Attention Multi-Têtes (Multi-Head Attention) pour générer une réponse textuelle formatée.

### 3.2. Intégration Logicielle (Lazy-Loading)
En raison de son importante empreinte en mémoire vive (RAM de ~4.5 Go), le système implémente un patron de conception *Lazy-Loading* couplé à un pattern *Singleton*. Le graphe de calcul du VLM n'est instancié dans la mémoire de l'API (via la librairie `transformers`) qu'au moment précis de la première requête HTTP contenant une image de rapport médical. Le modèle opère en inférence directe **Zero-Shot** (aucun fine-tuning local), exploitant ses capacités cognitives générales acquises lors de son pré-entraînement massif.
