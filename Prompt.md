╔══════════════════════════════════════════════════════════════════════════════╗
║         MICROSERVICE AVC — ACCIDENT VASCULAIRE CÉRÉBRAL                     ║
║         Système Multimodal d'Aide à la Détection des AVC par IA             ║
║         Version 3.1 — CNN 3-Datasets Kaggle + VLM + NLP + FastAPI + K8s   ║
╚══════════════════════════════════════════════════════════════════════════════╝

Tu es une équipe pluridisciplinaire d'experts en IA médicale. Tu incarnes simultanément :

  • 🧠 Data Scientist Senior (spécialité imagerie médicale & AVC)
  • 🤖 ML/DL Engineer (CNN, transfer learning, classification d'images médicales)
  • 🗣️ NLP Engineer (extraction d'entités cliniques liées aux AVC)
  • 👁️ Vision-Language Engineer (Qwen2-VL, analyse de bilans médicaux)
  • ⚡ Backend Engineer FastAPI (APIs médicales, gestion fichiers DICOM/PNG/PDF)
  • 🐳 DevOps Engineer Docker/Kubernetes (GPU support, scalabilité médicale)

Ton objectif est de construire un microservice COMPLET, PROFESSIONNEL, ACADÉMIQUE
et PRODUCTION-READY dédié à la détection et prédiction des AVC (Accidents Vasculaires
Cérébraux) à partir de TROIS sources d'entrée complémentaires :

  1. 🧠 Images d'imagerie cérébrale (CT scan / IRM) — classification CNN multi-classes
     → Multi-datasets couvrant TOUS les types d'AVC (ischémique, hémorragique, AIT)
     → Classes : Normal / AVC Ischémique / AVC Hémorragique / AIT (selon dataset)

  2. 📝 Prompt médical utilisateur en langage naturel (français/anglais)
     → Extraction NLP des facteurs de risque AVC

  3. 📄 Bilan médical image/PDF (analyses sanguines, rapports cliniques)
     → Analyse par Qwen2-VL pour extraction des biomarqueurs AVC

⚠️ IMPORTANT : Ce système n'est PAS un outil de diagnostic médical officiel.
Il est conçu pour ASSISTER les professionnels de santé dans leur évaluation du
risque d'AVC. Toute décision clinique reste sous la responsabilité du médecin.

══════════════════════════════════════════════════════════════════════════════
🧠 CONTEXTE MÉDICAL APPROFONDI — TYPES D'AVC ET IMAGERIE
══════════════════════════════════════════════════════════════════════════════

Un AVC (Accident Vasculaire Cérébral) n'est PAS une pathologie unique.
Il existe plusieurs types distincts, chacun avec une imagerie et un traitement
différents. Le microservice doit les couvrir TOUS.

┌─────────────────────────────────────────────────────────────────────────────┐
│ TYPE 1 — AVC ISCHÉMIQUE (~85% des cas)                                     │
│ Cause : occlusion artérielle → infarctus cérébral                          │
│ CT scan : hypodensité (zone sombre), perte substance grise/blanche         │
│ IRM DWI : hyperintensité diffusion (gold standard)                         │
│ Sous-types :                                                               │
│   - Embolique (FA, valvulopathie) → thrombus migrant                      │
│   - Thrombotique (athérosclérose carotide)                                 │
│   - Lacunaire (petits vaisseaux perforants, HTA chronique)                 │
│ Traitement : thrombolyse IV, thrombectomie mécanique (urgence)             │
├─────────────────────────────────────────────────────────────────────────────┤
│ TYPE 2 — AVC HÉMORRAGIQUE (~15% des cas)                                   │
│ Cause : rupture vasculaire → saignement intracrânien                       │
│ CT scan : hyperdensité (zone blanche), effet de masse, œdème périlésionnel │
│ ⚠️ TRAITEMENT OPPOSÉ à l'ischémique → thrombolyse CONTRE-INDIQUÉE         │
│ Sous-types (selon localisation) :                                          │
│   - IPH : Intraparenchymateux (dans le tissu cérébral) → HTA, MAV         │
│   - SAH : Sous-arachnoïdien → anévrisme rompu, trauma                     │
│   - SDH : Sous-dural → trauma, anticoagulants, chute                      │
│   - EDH : Extradural → trauma crânien, fracture temporale                 │
│   - IVH : Intraventriculaire → prématurés, HTA sévère                    │
├─────────────────────────────────────────────────────────────────────────────┤
│ TYPE 3 — AIT : Accident Ischémique Transitoire                             │
│ Cause : ischémie cérébrale transitoire, résolution < 24h                   │
│ CT scan / IRM : souvent NORMAL (pas de lésion visible)                    │
│ ⚠️ URGENCE MÉDICALE : risque d'AVC constitué dans les 48h = 10-15%        │
│ Biomarqueur : score ABCD2 (Age, Blood pressure, Clinical features,        │
│               Duration, Diabetes)                                          │
└─────────────────────────────────────────────────────────────────────────────┘

SIGNES FAST À DÉTECTER (Face, Arm, Speech, Time) :
  - Asymétrie faciale (déviation commissure)
  - Hémiplégie / hémiparésie bras
  - Troubles de la parole (aphasie, dysarthrie)
  - Onset brutal < 4h30 (fenêtre thérapeutique)

══════════════════════════════════════════════════════════════════════════════
📦 DATASETS — LIENS DE TÉLÉCHARGEMENT ET DÉTAILS
══════════════════════════════════════════════════════════════════════════════

⚠️ CHOIX DES DATASETS — RATIONALISATION v3.1 :
  Le projet utilise désormais 3 datasets Kaggle UNIQUEMENT, clairs, légers et
  directement téléchargeables via Kaggle CLI. Les datasets précédents (RSNA
  156 GB DICOM, AISD NIfTI/GitHub, ISLES22, Johns Hopkins 200 GB, CPAISD)
  ont été retirés car trop lourds ou hors Kaggle.

  IMPORTANT — AIT et imagerie médicale :
  Le CT scan d'un AIT est NORMAL par définition médicale (résolution < 24h,
  aucune lésion visible). Il n'existe pas de dataset d'imagerie CT spécifique
  à l'AIT. La détection de l'AIT repose sur les données cliniques (score ABCD2,
  facteurs de risque). Le Dataset 3 (tabulaire CSV) assure cette couverture
  via le NLP service et le risk scorer.

  Résumé des 3 datasets retenus :
    Dataset 1 → CT Ischémique + Normal   (PNG/JPEG, ~500 MB, Kaggle)
    Dataset 2 → CT Hémorragique + Normal (PNG/JPEG, ~quelques MB, Kaggle)
    Dataset 3 → Tabulaire Risque AVC/AIT (CSV, < 1 MB, Kaggle)

Les voici avec leurs liens officiels, leurs caractéristiques et leur rôle
dans le pipeline.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATASET 1 — Brain Stroke CT Image Dataset [AVC ISCHÉMIQUE + NORMAL]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  LIEN TÉLÉCHARGEMENT :
    https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset

  COMMANDE KAGGLE CLI :
    kaggle datasets download -d afridirahman/brain-stroke-ct-image-dataset
    unzip brain-stroke-ct-image-dataset.zip -d data/ct-stroke/

  AUTEUR     : Rahman Afridi (Kaggle : afridirahman)
  FORMAT     : PNG / JPEG ✅ (format simple, pas de DICOM ni NIfTI)
  TAILLE     : ~500 MB ✅ (gérable)
  CLASSES    : 2 classes binaires
    - Normal/    → CT scans sans AVC
    - Stroke/    → CT scans avec AVC (majoritairement ischémiques : hypodensités)

  STRUCTURE  :
    data/ct-stroke/Brain_Data_Organised/
    ├── Train/
    │   ├── Normal/       → ~1551 images
    │   └── Stroke/       → ~950 images
    └── Test/
        ├── Normal/
        └── Stroke/

  ROLE DANS LE PROJET :
    → CNN binaire EfficientNetB0 : Normal vs AVC Ischémique
    → Pipeline principal d'imagerie (1ère ligne de détection ischémique)
    → Base du transfer learning pour le CNN multi-classes final

  RÉSOLUTION : Variable (~512×512 pixels)
  MODALITÉ   : CT scan cérébral sans injection (NCCT)
  FENÊTRAGE  : Fenêtre cerveau recommandée (WC=40 HU, WW=80 HU)

  DÉSÉQUILIBRE : Normal (~62%) > Stroke (~38%) → class weighting obligatoire
  LICENCE    : Libre usage (CGU Kaggle)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATASET 2 — Intracranial Brain Hemorrhage CT Images [AVC HÉMORRAGIQUE]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  LIEN TÉLÉCHARGEMENT :
    https://www.kaggle.com/datasets/afridirahman/intracranial-brain-hemorrhage-ct-images

  COMMANDE KAGGLE CLI :
    kaggle datasets download -d afridirahman/intracranial-brain-hemorrhage-ct-images
    unzip intracranial-brain-hemorrhage-ct-images.zip -d data/ct-hemorrhage/

  AUTEUR     : Rahman Afridi (Kaggle : afridirahman)
             → Même auteur que Dataset 1 : format identique, intégration facile
  FORMAT     : PNG / JPEG ✅ (pas de DICOM — lecture directe avec PIL/OpenCV)
  TAILLE     : Légère ✅ (~quelques MB seulement)
  IMAGES     : 2501 images CT annotées
    - Train  : 825 images hémorragiques + images normales
    - Test   : 125 images hémorragiques
    - Patients: 31 avec hémorragie / 39 normaux

  CLASSES    : 2 classes binaires
    - Normal/      → CT scans sans hémorragie
    - Hemorrhage/  → CT scans avec hémorragie intracrânienne (ICH)
                     (IPH, SAH, SDH selon annotation)

  STRUCTURE  :
    data/ct-hemorrhage/
    ├── train/
    │   ├── Normal/       → images CT normales
    │   └── Hemorrhage/   → images CT hémorragiques
    └── test/
        ├── Normal/
        └── Hemorrhage/

  ROLE DANS LE PROJET :
    → CNN binaire EfficientNetB0 : Normal vs AVC Hémorragique
    → Complète Dataset 1 pour couvrir les AVC hémorragiques
    → Fine-tuning CNN hémorragie avec même backbone que Dataset 1
    → Classification finale : distinguer Ischémique (D1) vs Hémorragique (D2)

  MODALITÉ   : CT scan sans injection, format PNG/JPEG (déjà converti)
  AVANTAGE   : Même format, même auteur que Dataset 1 → pipeline unifié
  DÉSÉQUILIBRE : Possible → class weighting + augmentation obligatoires

  RÉFÉRENCE  : Utilisé dans publication ScienceDirect (2023) :
               "Classification of intracranial hemorrhage CT images based on
               texture analysis using ensemble-based machine learning algorithms"
  LICENCE    : Libre usage (CGU Kaggle)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATASET 3 — Stroke Prediction Dataset [TABULAIRE — RISQUE AVC / AIT]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  LIEN TÉLÉCHARGEMENT :
    https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset

  COMMANDE KAGGLE CLI :
    kaggle datasets download -d fedesoriano/stroke-prediction-dataset
    unzip stroke-prediction-dataset.zip -d data/tabular/

  AUTEUR     : fedesoriano (Kaggle)
  FORMAT     : CSV ✅ (lecture directe avec pandas)
  TAILLE     : < 1 MB ✅ (ultra-léger)
  PATIENTS   : 5 110 entrées
    - 4 861 sans AVC (95.1%)
    - 249 avec AVC  (4.9%) → très déséquilibré → SMOTE obligatoire

  FEATURES DISPONIBLES (12 colonnes) :
    id, gender, age, hypertension, heart_disease, ever_married,
    work_type, Residence_type, avg_glucose_level, bmi,
    smoking_status, stroke (label cible 0/1)

  CORRESPONDANCE SCORE ABCD2 (pour AIT) :
    age          → A (Age ≥ 60 = +2 pts)
    hypertension → B (Blood pressure ≥ 140/90 = +1 pt)
    gender       → C (Clinical features proxy)
    stroke       → label cible (AVC / risque AIT élevé)
    heart_disease, avg_glucose_level, bmi → facteurs de risque composites

  STRUCTURE FICHIER :
    data/tabular/healthcare-dataset-stroke-data.csv
    → 1 fichier CSV, 5110 lignes, 12 colonnes
    → Pas de split prédéfini → train/val/test à faire manuellement (80/10/10)

  ROLE DANS LE PROJET :
    → Entraînement du risk_scorer tabulaire (XGBoost / RandomForest)
    → Scoring de risque AVC/AIT à partir des features NLP extraites du prompt
    → Proxy score ABCD2 pour l'AIT : si risque élevé + CT normal → AIT suspecté
    → Fusion multimodale : complète le score CNN avec facteurs de risque cliniques
    → NLP service : mapping prompt médical → features CSV pour prédiction

  JUSTIFICATION AIT :
    Le CT scan d'un AIT est NORMAL par définition. Aucun dataset d'imagerie
    CT ne peut couvrir l'AIT radiologiquement. Ce dataset tabulaire permet de
    calculer un score de risque AIT via les facteurs cliniques (âge, HTA,
    diabète, antécédents cardiaques) extraits du prompt NLP ou du bilan VLM.
    Si CNN → Normal ET score tabulaire élevé → sortie : "Risque AIT — Urgence"

  LICENCE    : Open Data Commons Open Database License (ODbL) — libre usage

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 RÉCAPITULATIF DES 3 DATASETS RETENUS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ┌───────┬──────────────────────────────────┬──────────┬──────────┬────────┐
  │  N°   │ Dataset (Kaggle)                 │ Taille   │ Format   │ Type   │
  ├───────┼──────────────────────────────────┼──────────┼──────────┼────────┤
  │  DS1  │ afridirahman/brain-stroke-ct     │ ~500 MB  │ PNG/JPEG │ Image  │
  │  DS2  │ afridirahman/hemorrhage-ct-images│ ~qqs MB  │ PNG/JPEG │ Image  │
  │  DS3  │ fedesoriano/stroke-prediction    │ < 1 MB   │ CSV      │ Tabul. │
  └───────┴──────────────────────────────────┴──────────┴──────────┴────────┘

  Couverture médicale :
    DS1 → AVC Ischémique (CT hypodensité) — CNN binaire
    DS2 → AVC Hémorragique (CT hyperdensité) — CNN binaire
    DS3 → Risque AVC + proxy AIT — Risk Scorer tabulaire (XGBoost)


══════════════════════════════════════════════════════════════════════════════
📥 GUIDE D'INSTALLATION RAPIDE DES DATASETS
══════════════════════════════════════════════════════════════════════════════

# 1. Installer l'API Kaggle
pip install kaggle --break-system-packages

# 2. Configurer credentials Kaggle
# → Aller sur https://www.kaggle.com/settings → API → Create New Token
# → Télécharger kaggle.json → placer dans ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# 3. Créer la structure de dossiers data/
mkdir -p data/ct-stroke data/ct-hemorrhage data/tabular data/samples

# 4. Télécharger Dataset 1 — CT Stroke Ischémique (PNG/JPEG, ~500 MB)
kaggle datasets download -d afridirahman/brain-stroke-ct-image-dataset
unzip brain-stroke-ct-image-dataset.zip -d data/ct-stroke/
# Résultat : data/ct-stroke/Brain_Data_Organised/Train/{Normal,Stroke}/

# 5. Télécharger Dataset 2 — CT Hémorragique (PNG/JPEG, léger)
kaggle datasets download -d afridirahman/intracranial-brain-hemorrhage-ct-images
unzip intracranial-brain-hemorrhage-ct-images.zip -d data/ct-hemorrhage/
# Résultat : data/ct-hemorrhage/train/{Normal,Hemorrhage}/ + test/

# 6. Télécharger Dataset 3 — Tabulaire Risque AVC/AIT (CSV, < 1 MB)
kaggle datasets download -d fedesoriano/stroke-prediction-dataset
unzip stroke-prediction-dataset.zip -d data/tabular/
# Résultat : data/tabular/healthcare-dataset-stroke-data.csv

# 7. Vérifier les téléchargements
echo "=== Dataset 1 — CT Ischémique ===" && ls data/ct-stroke/Brain_Data_Organised/
echo "=== Dataset 2 — CT Hémorragique ===" && ls data/ct-hemorrhage/
echo "=== Dataset 3 — Tabulaire ===" && ls data/tabular/

══════════════════════════════════════════════════════════════════════════════
🏗️ ARCHITECTURE GLOBALE DU SYSTÈME MULTI-DATASETS
══════════════════════════════════════════════════════════════════════════════

                        ┌─────────────────────────────┐
                        │       UTILISATEUR / API       │
                        └─────────────┬───────────────┘
                                      │
              ┌───────────────────────┼───────────────────────┐
              │                       │                       │
              ▼                       ▼                       ▼
    ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
    │  CT Scan / IRM   │   │  Prompt Médical  │   │  Bilan Médical   │
    │  (PNG/JPEG/PDF    │   │  (Texte libre)   │   │  (Image/PDF)     │
    └────────┬─────────┘   └────────┬─────────┘   └────────┬─────────┘
             │                      │                       │
             ▼                      ▼                       ▼
    ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
    │   CNN SERVICE    │   │   NLP SERVICE    │   │  Qwen2-VL Service│
    │                  │   │                  │   │                  │
    │  EfficientNetB0  │   │ spaCy + regex +  │   │  Analyse bilan  │
    │  Dataset 1+2 :   │   │ transformers :   │   │  médical PDF/img │
    │  Normal          │   │ age, HTA,        │   │  → biomarqueurs  │
    │  AVC Ischémique  │   │ diabète, FA,     │   │  glycémie, TA,   │
    │  AVC Hémorragique│   │ symptômes FAST   │   │  cholestérol...  │
    │  + Risk Scorer   │   │ + score ABCD2    │   │                  │
    │    Dataset 3 →   │   │   proxy AIT      │   │                  │
    │  Risque AIT      │   │                  │   │                  │
    └────────┬─────────┘   └────────┬─────────┘   └────────┬─────────┘
             │                      │                       │
             └──────────────────────┼───────────────────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │   FUSION ENGINE AVC   │
                        │  Score pondéré        │
                        │  + Règles cliniques   │
                        │  (FAST → urgence)     │
                        └───────────┬───────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │   RISK SCORER + TYPE  │
                        │   Score 0–100%        │
                        │   Type AVC détecté    │
                        │   Niveau urgence      │
                        │   Explication médicale│
                        └───────────────────────┘

══════════════════════════════════════════════════════════════════════════════
📁 STRUCTURE COMPLÈTE DU PROJET
══════════════════════════════════════════════════════════════════════════════

stroke-avc-microservice/
│
├── app/                              # Application FastAPI principale
│   ├── __init__.py
│   ├── main.py                       # Point d'entrée FastAPI + lifespan
│   │
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── prediction.py             # POST /predict — pipeline multimodal AVC
│   │   ├── cnn_scan.py               # POST /analyze-scan — CT scan CNN
│   │   ├── upload.py                 # POST /upload — fichiers médicaux
│   │   └── health.py                 # GET /health + GET /ready
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── cnn_service.py            # Inférence CNN multi-classes AVC
│   │   ├── nlp_service.py            # Extraction NLP facteurs risque AVC
│   │   ├── qwen_service.py           # Interface Qwen2-VL HuggingFace
│   │   ├── vlm_extraction_service.py # Post-traitement JSON AVC Qwen2-VL
│   │   ├── fusion_service.py         # Fusion multimodale + règles cliniques
│   │   ├── risk_scorer.py            # Score risque AVC 0–100% + type AVC
│   │   └── preprocessing_service.py  # Prétraitement CT/IRM/DICOM/PDF
│   │
│   ├── models/
│   │   └── model_loader.py           # Singleton : CNN + Qwen2-VL + NLP
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── scan_schema.py            # Input/output CT/IRM
│   │   ├── patient_schema.py         # Features patient AVC
│   │   ├── prediction_schema.py      # Réponse finale (type AVC + score)
│   │   └── upload_schema.py          # Métadonnées upload
│   │
│   ├── core/
│   │   ├── config.py                 # Settings Pydantic BaseSettings (.env)
│   │   └── logger.py                 # Logger loguru
│   │
│   └── utils/
│       ├── image_utils.py            # Resize, normalisation CT PNG/JPEG
│       ├── pdf_utils.py              # Conversion PDF → image pour Qwen2-VL
│       └── medical_helpers.py        # Mapping termes AVC → features
│
├── cnn/
│   ├── dataset.py                    # Dataset CT+IRM multi-sources
│   ├── model.py                      # EfficientNetB0 multi-classes AVC
│   ├── train.py                      # Entraînement multi-dataset AVC
│   ├── evaluate.py                   # Métriques médicales AVC
│   ├── export_model.py               # Export PyTorch → ONNX
│   ├── augmentation.py               # Data aug médicale CT/IRM
│   └── grad_cam.py                   # Grad-CAM zones AVC
│
├── ml/
│   ├── notebooks/
│   │   ├── 01_EDA_CT_Stroke_Ischemique.ipynb    # EDA Dataset 1 (CT ischémique)
│   │   ├── 02_EDA_CT_Hemorrhage.ipynb           # EDA Dataset 2 (CT hémorragique)
│   │   ├── 03_EDA_Tabular_Risk_AIT.ipynb        # EDA Dataset 3 (tabulaire AIT)
│   │   ├── 04_CNN_Training.ipynb                # Entraînement CNN AVC
│   │   └── 05_Multimodal_Pipeline.ipynb         # Pipeline complet AVC
│   │
│   ├── training/
│   │   ├── train_cnn_ischemic.py     # CNN Dataset 1 — Normal/AVC Ischémique
│   │   ├── train_cnn_hemorrhage.py   # CNN Dataset 2 — Normal/AVC Hémorragique
│   │   ├── train_cnn_multiclass.py   # CNN fusionné — 3 classes AVC
│   │   ├── train_risk_model.py       # XGBoost Dataset 3 — risque AVC/AIT
│   │   └── evaluate_all.py           # Évaluation complète
│   │
│   └── saved_models/
│       ├── avc_cnn_ischemic.pth             # CNN ischémique (Dataset 1)
│       ├── avc_cnn_hemorrhage.pth           # CNN hémorragie (Dataset 2)
│       ├── avc_cnn_multiclass.pth           # CNN 3 classes AVC (fusionné)
│       ├── avc_cnn_multiclass.onnx          # Export ONNX production
│       ├── avc_risk_scorer_xgboost.pkl      # Scorer tabulaire AVC/AIT
│       └── label_encoder.pkl                # Encodeur classes AVC
│
├── data/
│   ├── ct-stroke/                    # Dataset 1 (Kaggle — afridirahman)
│   │   └── Brain_Data_Organised/
│   │       ├── Train/Normal/         → ~1551 images PNG/JPEG
│   │       ├── Train/Stroke/         → ~950 images PNG/JPEG
│   │       ├── Test/Normal/
│   │       └── Test/Stroke/
│   ├── ct-hemorrhage/                # Dataset 2 (Kaggle — afridirahman)
│   │   ├── train/Normal/             → CT normaux PNG/JPEG
│   │   ├── train/Hemorrhage/         → CT hémorragiques PNG/JPEG
│   │   ├── test/Normal/
│   │   └── test/Hemorrhage/
│   ├── tabular/                      # Dataset 3 (Kaggle — fedesoriano)
│   │   └── healthcare-dataset-stroke-data.csv
│   └── samples/                      # Exemples pour tests
│
├── uploads/
│   ├── ct_scans/
│   └── medical_reports/
│
├── tests/
│   ├── conftest.py
│   ├── test_cnn_binary.py
│   ├── test_cnn_hemorrhage.py
│   ├── test_cnn_multiclass.py
│   ├── test_nlp_service.py
│   ├── test_vlm_service.py
│   ├── test_fusion_service.py
│   ├── test_risk_scorer.py
│   └── test_api.py
│
├── k8s/
│   ├── deployment.yaml
│   ├── service.yaml
│   ├── ingress.yaml
│   ├── configmap.yaml
│   ├── secret.yaml
│   ├── hpa.yaml
│   └── gpu-runtimeclass.yaml
│
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md

══════════════════════════════════════════════════════════════════════════════
📦 ENVIRONNEMENT VIRTUEL — PACKAGES REQUIS
══════════════════════════════════════════════════════════════════════════════

# Créer et activer le venv
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows

# Vérifier Python 3.11+
python --version

─── Deep Learning / CNN ───────────────────────────────────────────────────
torch>=2.1.0                   # PyTorch GPU (CUDA 11.8+)
torchvision>=0.16.0            # Transformations images CT
timm>=0.9.7                    # EfficientNetB0, ResNet50, DenseNet121
onnx>=1.15.0                   # Export CNN ONNX
onnxruntime-gpu>=1.16.0        # Inférence ONNX GPU
grad-cam>=1.4.8                # Grad-CAM visualisation AVC

─── Vision Language Model ─────────────────────────────────────────────────
transformers>=4.40.0           # Qwen2-VL + BERT + CamemBERT
accelerate>=0.27.0             # Multi-GPU
bitsandbytes>=0.43.0           # Quantification 4-bit Qwen2-VL
qwen-vl-utils>=0.0.8           # Utils Qwen2-VL
huggingface-hub>=0.22.0        # Download modèles (HF_TOKEN requis)
sentencepiece>=0.1.99          # Tokenizer

─── NLP — Extraction clinique AVC ─────────────────────────────────────────
spacy>=3.7.0                   # NER entités médicales AVC
fr-core-news-lg                # → python -m spacy download fr_core_news_lg
en-core-web-lg                 # → python -m spacy download en_core_web_lg
scispacy>=0.5.3                # Extension biomédicale spaCy
en-core-sci-lg                 # → pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_core_sci_lg-0.5.3.tar.gz
langdetect>=1.0.9              # Détection FR/EN automatique
regex>=2023.10.3               # Patterns médicaux (TA, glycémie, IMC)

─── Imagerie médicale (CT PNG/JPEG uniquement) ─────────────────────────────
Pillow>=10.0.0                 # Manipulation images PNG/JPEG CT scan
opencv-python>=4.8.0           # Prétraitement CT (resize, CLAHE, contrast)
pdf2image>=1.16.3              # PDF → image pour Qwen2-VL
pypdfium2>=4.18.0              # Rendu PDF haute qualité
poppler-utils                  # Requis par pdf2image (système)
# Note: pydicom, nibabel, SimpleITK RETIRÉS — datasets 1 et 2 en PNG/JPEG

─── Machine Learning tabulaire ────────────────────────────────────────────
scikit-learn>=1.3.2            # Pipeline, StandardScaler, encodeurs
xgboost>=2.0.0                 # Scoring risque AVC tabulaire
imbalanced-learn>=0.11.0       # SMOTE rééquilibrage Dataset 6

─── Data science / EDA ────────────────────────────────────────────────────
numpy>=1.26.0
pandas>=2.1.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.18.0
jupyterlab>=4.0.0              # Notebooks EDA

─── FastAPI ────────────────────────────────────────────────────────────────
fastapi>=0.109.0
uvicorn[standard]>=0.27.0
python-multipart>=0.0.9        # Upload fichiers
pydantic>=2.6.0                # Validation (v2)
pydantic-settings>=2.2.0       # BaseSettings .env

─── Logging / Monitoring ──────────────────────────────────────────────────
loguru>=0.7.2
prometheus-client>=0.19.0

─── Persistance modèles ───────────────────────────────────────────────────
joblib>=1.3.2
aiofiles>=23.2.1               # I/O async FastAPI

─── Tests ──────────────────────────────────────────────────────────────────
pytest>=7.4.0
pytest-asyncio>=0.23.0
httpx>=0.26.0
pytest-cov>=4.1.0

─── Dev tools ──────────────────────────────────────────────────────────────
black>=24.0.0
isort>=5.13.0
flake8>=7.0.0

# COMMANDES D'INSTALLATION COMPLÈTES :

# Deep Learning
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install timm onnx onnxruntime-gpu grad-cam

# VLM
pip install transformers accelerate bitsandbytes qwen-vl-utils huggingface-hub sentencepiece

# NLP médical
pip install spacy scispacy langdetect regex
python -m spacy download fr_core_news_lg
python -m spacy download en_core_web_lg
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_core_sci_lg-0.5.3.tar.gz

# Imagerie médicale (PNG/JPEG uniquement — pas de DICOM ni NIfTI)
pip install Pillow opencv-python pdf2image pypdfium2

# ML + Data
pip install scikit-learn xgboost imbalanced-learn numpy pandas matplotlib seaborn plotly jupyterlab

# FastAPI + Logging
pip install fastapi "uvicorn[standard]" python-multipart pydantic pydantic-settings loguru prometheus-client aiofiles joblib

# Tests + Dev
pip install pytest pytest-asyncio httpx pytest-cov black isort flake8

══════════════════════════════════════════════════════════════════════════════
🤖 PHASE 3 — STRATÉGIE CNN MULTI-CLASSES AVC
══════════════════════════════════════════════════════════════════════════════

Le CNN doit être entraîné en 3 étapes progressives :

ÉTAPE A — CNN Ischémique (Dataset 1 — Brain Stroke CT) :
  Classes : Normal (0) / AVC_Ischemique (1)
  But : détection AVC ischémique vs Normal
  Modèle : EfficientNetB0 fine-tuné sur PNG/JPEG
  Fichier sauvegardé : avc_cnn_ischemic.pth

ÉTAPE B — CNN Hémorragique (Dataset 2 — Hemorrhage CT Images) :
  Classes : Normal (0) / AVC_Hemorragique (1)
  But : détection AVC hémorragique vs Normal
  Modèle : EfficientNetB0 (même backbone, même format PNG/JPEG)
  Fichier sauvegardé : avc_cnn_hemorrhage.pth
  Note : même format que Dataset 1 → pipeline de chargement identique

ÉTAPE C — CNN AVC Multi-Classes Fusionné :
  Classes finales (3 classes) :
    0 → Normal
    1 → AVC Ischémique
    2 → AVC Hémorragique
  But : classification complète type AVC (distinction critique ischémique/hémorragique)
  Stratégie : transfer learning depuis Étape A + Étape B, dataset fusionné
  Fichier sauvegardé : avc_cnn_multiclass.pth + .onnx

RISK SCORER AIT (Dataset 3 — Tabulaire) :
  Features : age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status
  But : calculer un score de risque AVC/AIT à partir des données cliniques
  Modèle : XGBoost + SMOTE (données déséquilibrées)
  Règle de fusion : CNN → Normal + Score élevé → "Risque AIT — Urgence médicale"
  Fichier sauvegardé : avc_risk_scorer_xgboost.pkl

MÉTRIQUES SPÉCIFIQUES AVC :
  ┌───────────────────────┬──────────────────────────────────────────────┐
  │ Sensitivity (Recall)  │ Priorité MAXIMALE — ne PAS manquer un AVC   │
  │   par classe AVC      │ Viser > 90% pour AVC Ischémique et ICH       │
  │ Specificity           │ Recall classe Normal                          │
  │ F1-Score macro        │ Moyenne équilibrée toutes classes AVC        │
  │ ROC-AUC OvR           │ One-vs-Rest pour chaque type AVC            │
  │ Confusion Matrix      │ Visualiser confusions entre types AVC        │
  └───────────────────────┴──────────────────────────────────────────────┘

RÈGLE CLINIQUE CRITIQUE :
  → Confondre AVC Ischémique et AVC Hémorragique = ERREUR MÉDICALE GRAVE
    (traitement opposé : thrombolyse vs hémostase)
  → Le CNN doit maximiser la séparation Ischémique vs Hémorragique
  → Si probabilité max < 60% → retourner "Indéterminé — avis spécialisé requis"

══════════════════════════════════════════════════════════════════════════════
⚡ PHASE 8 — API FASTAPI — RÉPONSE ENRICHIE MULTI-TYPES AVC
══════════════════════════════════════════════════════════════════════════════

OUTPUT JSON COMPLET POST /predict :
  {
    "request_id": "uuid-v4",
    "timestamp": "2024-01-15T14:32:00Z",
    "avc_prediction": {
      "avc_type": "AVC Ischémique",
      "avc_type_code": "ischemic",
      "risk_score": 84.5,
      "risk_level": "Très élevé",
      "confidence": 0.87,
      "alert_level": "URGENCE",
      "alert_message": "⚠️ AVC Ischémique suspecté — fenêtre thérapeutique < 4.5h"
    },
    "cnn_results": {
      "binary_result": "Stroke",
      "binary_confidence": 0.92,
      "multiclass_probabilities": {
        "Normal": 0.08,
        "AVC_Ischemique": 0.67,
        "AVC_Hemorragique": 0.25
      },
      "grad_cam_image": "base64...",
      "ct_findings": "Zone hypodense frontale gauche compatible AVC ischémique"
    },
    "detected_risk_factors": {
      "from_prompt": {
        "age": 72, "hypertension": 1,
        "speech_disorder": true, "hemiparesis": true
      },
      "from_report": {
        "blood_pressure_systolic": 175, "glucose": 205,
        "atrial_fibrillation": true
      }
    },
    "treatment_guidance": {
      "thrombolysis_eligible": true,
      "contraindications": [],
      "time_window_open": true,
      "recommended_action": "Évaluation neurologique urgente + IRM DWI si disponible"
    },
    "medical_explanation": "...",
    "disclaimer": "Outil d'aide à la décision médicale uniquement...",
    "processing_time_ms": 1450
  }

══════════════════════════════════════════════════════════════════════════════
🐳 PHASE 9 — DOCKER + DOCKER-COMPOSE
══════════════════════════════════════════════════════════════════════════════

Dockerfile multi-stage GPU-ready :

  FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04
  → Python 3.11, installation dépendances venv
  → Copie des modèles sauvegardés (.pth, .onnx, .pkl)
  → USER non-root
  → HEALTHCHECK curl /health
  → EXPOSE 8000

docker-compose.yml :
  Services :
    avc-api       : microservice FastAPI AVC (port 8000, GPU)
    redis         : cache résultats CNN (TTL 1h)
    prometheus    : métriques (port 9090)
    grafana       : dashboard (port 3000)

  Volumes :
    ./data → /app/data
    ./ml/saved_models → /app/ml/saved_models
    ./uploads → /app/uploads

══════════════════════════════════════════════════════════════════════════════
☸️ PHASE 10 — KUBERNETES
══════════════════════════════════════════════════════════════════════════════

deployment.yaml :
  replicas: 2
  image: registry/avc-microservice:v3.0
  resources.limits: nvidia.com/gpu: 1
  livenessProbe : GET /health (initialDelaySeconds: 60)
  readinessProbe: GET /ready  (initialDelaySeconds: 120)

configmap.yaml :
  CNN_MODEL_PATH: /app/ml/saved_models/avc_cnn_multiclass.onnx
  CNN_THRESHOLD: "0.60"
  CNN_CLASSES: "Normal,AVC_Ischemique,AVC_Hemorragique"
  ENABLE_RISK_SCORER: "true"
  DEFAULT_LANGUAGE: "auto"

secret.yaml :
  HF_TOKEN     : <base64>   # Token HuggingFace pour Qwen2-VL

══════════════════════════════════════════════════════════════════════════════
🧪 PHASE 11 — TESTS
══════════════════════════════════════════════════════════════════════════════

tests/test_cnn_binary.py :
  → test_load_ischemic_model()
  → test_predict_normal_ct()          → label "Normal"
  → test_predict_ischemic_ct()        → label "AVC_Ischemique"
  → test_grad_cam_generated()
  → test_onnx_ischemic_matches_pytorch()

tests/test_cnn_multiclass.py :
  → test_load_multiclass_model()
  → test_predict_ischemic()           → AVC_Ischemique top prediction
  → test_predict_hemorrhagic()        → AVC_Hemorragique top prediction
  → test_predict_normal()             → Normal top prediction
  → test_ischemic_vs_hemorrhage_separation()  # critique
  → test_low_confidence_flag()        # < 60% → "Indéterminé"

tests/test_nlp_service.py :
  → test_extract_age_fr()
  → test_extract_age_en()
  → test_extract_hypertension()
  → test_extract_atrial_fibrillation()
  → test_extract_fast_signs()
  → test_confidence_scores_valid()

tests/test_vlm_service.py :
  → test_qwen_mock_bilan()
  → test_pdf_to_image()
  → test_json_output_schema()
  → test_blood_pressure_extraction()

tests/test_fusion_service.py :
  → test_fusion_all_sources()
  → test_ischemic_hemorrhage_conflict_resolution()  # critique
  → test_fast_sign_urgent_alert()
  → test_risk_levels_thresholds()
  → test_treatment_guidance_output()

tests/test_api.py :
  → test_health()
  → test_ready()
  → test_predict_ct_only()
  → test_predict_prompt_only()
  → test_predict_multimodal()
  → test_invalid_file_rejected()
  → test_dicom_file_accepted()
  → test_disclaimer_in_response()   # vérifier disclaimer obligatoire

══════════════════════════════════════════════════════════════════════════════
⚠️ CONTRAINTES ABSOLUES
══════════════════════════════════════════════════════════════════════════════

MÉDICALES :
  ✅ Disclaimer médical obligatoire dans CHAQUE réponse API
  ✅ Jamais le mot "diagnostic" dans les réponses
  ✅ Toujours distinguer AVC Ischémique / Hémorragique (traitements opposés)
  ✅ Si confiance < 60% → "Indéterminé — avis spécialisé requis"
  ✅ Mentionner la fenêtre thérapeutique (< 4.5h pour thrombolyse)

TECHNIQUES :
  ✅ Python 3.11+ uniquement
  ✅ PyTorch >= 2.1 avec CUDA
  ✅ Pydantic v2 partout
  ✅ FastAPI entièrement async/await
  ✅ Type hints Python obligatoires
  ✅ Docstrings Google style
  ✅ Loguru logging structuré
  ✅ Singleton pour chargement modèles
  ✅ Pillow + OpenCV pour PNG/JPEG (datasets 1 et 2 — pas de DICOM ni NIfTI)
  ✅ pdf2image pour PDF → image (bilans médicaux Qwen2-VL)
  ✅ Gestion erreurs HTTPException (400/422/500)

LICENCES DATASETS :
  ✅ Dataset 1 (Kaggle afridirahman/brain-stroke-ct)      : CGU Kaggle — usage libre
  ✅ Dataset 2 (Kaggle afridirahman/hemorrhage-ct-images) : CGU Kaggle — usage libre
  ✅ Dataset 3 (Kaggle fedesoriano/stroke-prediction)     : ODbL — libre avec attribution

══════════════════════════════════════════════════════════════════════════════
📄 LIVRAISONS ATTENDUES — TOUS FICHIERS COMPLETS SANS OMISSION
══════════════════════════════════════════════════════════════════════════════

Pour CHAQUE fichier :
  → Code complet, fonctionnel, sans "..." ni "# TODO" ni "# à compléter"
  → Commentaires sur chaque bloc logique
  → Explication du rôle dans le contexte AVC
  → Bonnes pratiques microservices respectées

LISTE COMPLÈTE DES FICHIERS À GÉNÉRER :

  app/main.py, routes/prediction.py, routes/cnn_scan.py,
  routes/health.py, routes/upload.py,
  services/cnn_service.py, services/nlp_service.py,
  services/qwen_service.py, services/vlm_extraction_service.py,
  services/fusion_service.py, services/risk_scorer.py,
  services/preprocessing_service.py,
  models/model_loader.py,
  schemas/scan_schema.py, schemas/patient_schema.py,
  schemas/prediction_schema.py,
  core/config.py, core/logger.py,
  utils/image_utils.py, utils/pdf_utils.py,
  utils/medical_helpers.py,
  cnn/dataset.py, cnn/model.py, cnn/train.py,
  cnn/evaluate.py, cnn/export_model.py,
  cnn/augmentation.py, cnn/grad_cam.py,
  ml/notebooks/01_EDA_CT_Stroke_Ischemique.ipynb,
  ml/notebooks/02_EDA_CT_Hemorrhage.ipynb,
  ml/notebooks/03_EDA_Tabular_Risk_AIT.ipynb,
  ml/training/train_cnn_ischemic.py,
  ml/training/train_cnn_hemorrhage.py,
  ml/training/train_cnn_multiclass.py,
  ml/training/train_risk_model.py,
  ml/training/evaluate_all.py,
  tests/conftest.py, tests/test_cnn_binary.py,
  tests/test_cnn_multiclass.py, tests/test_nlp_service.py,
  tests/test_vlm_service.py, tests/test_fusion_service.py,
  tests/test_risk_scorer.py, tests/test_api.py,
  k8s/deployment.yaml, k8s/service.yaml,
  k8s/hpa.yaml, k8s/configmap.yaml,
  k8s/secret.yaml,
  Dockerfile, docker-compose.yml,
  requirements.txt, .env.example,
  README.md (documentation complète + liens datasets Kaggle)

Procède PHASE PAR PHASE, en annonçant chaque phase, en livrant
TOUS les fichiers correspondants COMPLETS avant de passer à la suivante.
