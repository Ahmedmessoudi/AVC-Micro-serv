# MICROSERVICE AVC — ACCIDENT VASCULAIRE CÉRÉBRAL (V3.1)

Système multimodal d'aide à la détection des AVC par IA, combinant l'analyse d'images médicales (CT Scans), le traitement du langage naturel (NLP) et des grands modèles de langage visuel (VLM).

Ce projet a été refondu en version 3.1 pour utiliser **exclusivement des datasets légers de Kaggle**, supprimant la dépendance aux énormes datasets DICOM/NIfTI.

⚠️ **AVERTISSEMENT MÉDICAL** : Ce microservice est conçu uniquement à des fins de recherche et de démonstration. Il ne constitue **PAS** un dispositif médical et ne doit pas être utilisé pour poser un diagnostic clinique réel.

---

## 🏗️ Architecture Technique

L'architecture s'articule autour de 3 composants IA majeurs fusionnés dans une API FastAPI :

1.  **CNN Multi-Classes (EfficientNet-B3 Fine-tuné)** :
    *   **Rôle** : Analyse d'imagerie (CT scans cérébraux au format PNG/JPEG).
    *   **Classes** : `Normal`, `AVC_Ischemique` (hypodensité), `AVC_Hemorragique` (hyperdensité).
    *   **Entrée** : images 260x260, tête profonde avec régularisation (Dropout, LayerNorm).
    *   **Entraînement** : 2 phases (tête puis fine-tuning complet), Focal Loss + Mixup, sampling pondéré.
    *   **Datasets** : Kaggle Brain Stroke CT + Kaggle Hemorrhage CT.
    *   **Bonus** : Génération de cartes d'activation *Grad-CAM* pour l'explicabilité visuelle.
    *   **Modèles binaires** : EfficientNet-B2 pour les variantes Ischémique et Hémorragique (optionnels).
2.  **Moteur de Règles NLP & Score de Risque Tabulaire** :
    *   **Rôle** : Analyse du prompt médical textuel pour extraire les facteurs de risque.
    *   **Extraction (Spacy/Regex)** : Âge, sexe, HTA, diabète, fibrillation auriculaire, etc.
    *   **Détection Urgence** : Recherche de signes cliniques d'urgence (Signes **FAST**).
    *   **Risk Scorer (sélection automatique)** : Entraîne XGBoost/RandomForest/LogReg et sauvegarde le meilleur modèle selon le F1-score.
3.  **VLM (Vision Language Model — Qwen2-VL-2B-Instruct)** :
    *   **Rôle** : Analyse de rapports médicaux (PDF ou images) de biologie/admission.
    *   **Action** : Extraction structurée des biomarqueurs (Glycémie, IMC, tension artérielle) par prompt engineering vision-texte.

---

## 📦 Datasets Utilisés (Kaggle Uniquement)

Le projet utilise 3 datasets Kaggle, téléchargeables facilement via l'API.

| N° | Dataset | Lien Kaggle | Format | Rôle |
| :--- | :--- | :--- | :--- | :--- |
| **DS1** | Brain Stroke CT | [Lien](https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset) | PNG/JPEG | Entraînement CNN (Normal vs Ischémique) |
| **DS2** | Brain Hemorrhage CT | [Lien](https://www.kaggle.com/datasets/afridirahman/intracranial-brain-hemorrhage-ct-images) | PNG/JPEG | Entraînement CNN (Normal vs Hémorragique) |
| **DS3** | Stroke Prediction | [Lien](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) | CSV | Entraînement XGBoost (Score de risque + Proxy AIT) |

### Téléchargement rapide :
```bash
pip install kaggle
# Assurez-vous que ~/.kaggle/kaggle.json est configuré
mkdir -p data
kaggle datasets download -d afridirahman/brain-stroke-ct-image-dataset
unzip brain-stroke-ct-image-dataset.zip -d data/AVC\ Ischémique\ +\ Normal/
kaggle datasets download -d afridirahman/intracranial-brain-hemorrhage-ct-images
unzip intracranial-brain-hemorrhage-ct-images.zip -d data/AVC\ Hémorragique/Original/
kaggle datasets download -d fedesoriano/stroke-prediction-dataset
unzip stroke-prediction-dataset.zip -d data/
```

### Structure attendue des données :
```
data/
    AVC Ischémique + Normal/
        Normal/
        Stroke/
    AVC Hémorragique/Original/
        Train/Normal/
        Train/Hemorrhage/
        Test/Normal/
        Test/Hemorrhage/
    healthcare-dataset-stroke-data.csv
```

---

## 🚀 Démarrage Rapide (Installation Locale)

### 1. Environnement Virtuel
```bash
python -m venv venv
source venv/bin/activate  # Sous Windows: venv\Scripts\activate
```

### 2. Installation des Dépendances
```bash
pip install -r requirements.txt
```

### 3. Configuration
```bash
cp .env.example .env
```
*(Optionnel : ajustez les chemins dans `.env` si vos dossiers diffèrent).*

### 4. Entraînement des Modèles
Le système nécessite que les modèles soient entraînés avant le lancement de l'API.
```bash
# Entraîner le CNN ischémique (Dataset 1)
python ml/training/train_cnn_ischemic.py

# Entraîner le CNN hémorragique (Dataset 2)
python ml/training/train_cnn_hemorrhage.py

# Fusionner et entraîner le CNN final à 3 classes
python ml/training/train_cnn_multiclass.py

# Entraîner le modèle de risque tabulaire (Dataset 3)
python ml/training/train_risk_model.py
```
Si vous avez déjà entraîné sur Colab, copiez simplement les modèles dans `ml/saved_models/`.

### 5. Lancement de l'API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
L'API sera disponible sur `http://localhost:8000`. Documentation Swagger : `http://localhost:8000/docs`.

---

## 🐳 Déploiement Docker & Kubernetes

Le projet inclut une configuration prête pour la production.

### Docker Compose (Déploiement local simple)
```bash
docker-compose up --build -d
```

### Kubernetes (Cluster)
```bash
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/secret.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
```

---

## 🧪 Tests

Exécuter la suite de tests complète :
```bash
pytest tests/ -v
```

---

## 📌 Routes API Principales

*   `GET /health` : Vérification du statut (Liveness).
*   `GET /ready` : Vérification du chargement des modèles (Readiness).
*   `POST /predict` : Pipeline complet. Prend en entrée :
    *   `prompt` (Texte libre)
    *   `scan_file` (Image CT - Optionnel)
    *   `report_file` (PDF/Image - Optionnel)
*   `POST /analyze-scan` : Analyse d'un scan CT uniquement.
*   `POST /analyze-report` : Extraction VLM d'un rapport biologique uniquement.
