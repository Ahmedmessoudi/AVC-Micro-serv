# 🧪 Guide de Test : Microservice AVC V3.1

Ce guide vous accompagnera pas à pas pour tester l'API FastAPI et vérifier le bon fonctionnement du système multimodal (NLP, CNN, VLM, Risk Scorer).

## 🛠️ 1. Lancement de l'API

Avant de tester, assurez-vous que votre environnement virtuel est activé et que l'API est lancée.

> [!IMPORTANT]
> Si la commande `uvicorn` échoue avec une erreur "Fatal error in launcher", utilisez plutôt `python -m uvicorn` !

```bash
# Lancer le serveur en local
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Vous pouvez maintenant utiliser l'interface interactive Swagger en ouvrant votre navigateur à l'adresse :
👉 **[http://localhost:8000/docs](http://localhost:8000/docs)**

---

## 🩺 2. Explication de la route `/health`

Si vous testez la route `GET /health`, vous verrez par défaut ceci :
```json
{
  "status": "healthy",
  "model_loaded": false,
  "vlm_loaded": false,
  "risk_scorer_loaded": false,
  "version": "3.1.0"
}
```
**C'est tout à fait normal !**
- `risk_scorer_loaded: true` : Le modèle de risque a été entraîné et chargé (sinon `false`).
- `vlm_loaded: false` : Le modèle Qwen2-VL est configuré en mode "Lazy-Loading". Il prend plusieurs Go de RAM et ne se chargera que lors de la toute première requête contenant une image de bilan sanguin.
- `model_loaded: false` : Cela concerne la vision CNN. Le modèle n'existe pas encore. **Pour qu'il passe à `true`, vous devez l'entraîner** (voir l'étape 3 ci-dessous).

---

## 🧠 3. Entraîner le CNN (Pour activer `model_loaded: true`)

Pour pouvoir analyser des scanners cérébraux (images), vous devez générer le modèle Pytorch. Ouvrez un **deuxième terminal**, activez votre `venv`, et lancez ces commandes :

```bash
# Entraîner l'Ischémique
python ml/training/train_cnn_ischemic.py

# Entraîner l'Hémorragique
python ml/training/train_cnn_hemorrhage.py

# Entraîner le Multiclasses (qui sera utilisé par l'API)
python ml/training/train_cnn_multiclass.py
```
Dès que ce sera terminé, l'API détectera le nouveau fichier `avc_cnn_multiclass.pth` et `/health` passera au vert !
👉 **[http://localhost:8000/docs](http://localhost:8000/docs)**

---

## 👨‍⚕️ 4. Scénarios de Tests (Via Swagger UI ou `curl`)

Voici plusieurs cas cliniques à tester dans l'endpoint `POST /predict`. 
*Dans l'interface Swagger, cliquez sur `Try it out`, remplissez le champ `prompt` et cliquez sur `Execute`.*

### 🟢 Scénario 1 : Patient Sain (Risque Faible)
**Objectif :** Vérifier que le modèle de risque tabulaire attribue un score faible.
* **Prompt :** 
  > "Je suis un jeune homme de 25 ans. Je suis en parfaite santé, je ne fume pas et ma tension est normale. Ma glycémie est de 90 mg/dl."
* **Résultat Attendu :** `avc_type: "Normal"`, `risk_level: "Très faible"` ou `"Faible"`.

### 🟡 Scénario 2 : Patient à Risque Élevé (Sans Scanner)
**Objectif :** Vérifier l'extraction NLP de l'âge, de l'hypertension et de la fibrillation auriculaire.
* **Prompt :** 
  > "Patient homme de 72 ans, ancien fumeur. Antécédents d'hypertension artérielle sévère et de fibrillation auriculaire chronique. IMC à 32."
* **Résultat Attendu :** `risk_score: > 50%`, les `detected_risk_factors` doivent bien contenir `"hypertension": 1`, `"atrial_fibrillation": true` et `"smoking_status": "formerly smoked"`.

### 🔴 Scénario 3 : Urgence AIT (Signes FAST)
**Objectif :** Vérifier que la détection de signes FAST augmente l'urgence clinique même sans scanner.
* **Prompt :** 
  > "Ma grand-mère de 80 ans a un début brutal d'asymétrie faciale et une aphasie sévère depuis ce matin. Elle souffre de maladie cardiaque."
* **Résultat Attendu :** `avc_type: "AIT_Suspect"` (Accident Ischémique Transitoire Suspecté), `alert_level: "URGENCE"`, avec les signes FAST détectés dans les facteurs de risque (`facial_asymmetry: true`, `speech_disorder: true`, `sudden_onset: true`).

---

## 🖼️ 5. Test de la Vision (CNN)

*Note : Pour que ce test soit pleinement précis, vous devez d'abord entraîner le CNN (voir README.md).*

Dans Swagger UI, utilisez l'endpoint `POST /analyze-scan` ou `POST /predict` (en attachant un fichier au champ `scan_file`) :

1. Prenez une image (PNG/JPEG) du dataset **DS1** ou **DS2** (dossier `data/AVC Ischémique + Normal/` ou `data/AVC Hémorragique/Original/`).
2. Uploadez-la via l'interface.
3. **Résultat Attendu :** L'API vous renverra le type d'AVC détecté sur le scanner (`AVC_Ischemique` ou `AVC_Hemorragique`) ainsi qu'une image `grad_cam_image` (en base64) montrant la zone affectée en rouge/bleu.

---

## 📄 6. Test du VLM (Analyse de Rapport)

*Note : Le téléchargement du modèle Qwen2-VL par HuggingFace peut prendre quelques instants lors du tout premier appel.*

Dans Swagger UI, utilisez l'endpoint `POST /analyze-report` ou `POST /predict` (champ `report_file`) :

1. Uploadez une image ou un PDF factice d'un bilan sanguin ou d'un rapport d'admission (vous pouvez taper un faux rapport sur Word, faire une capture d'écran, et l'uploader).
2. **Exemple de contenu du faux rapport :** "Bilan Sanguin : Patient masculin, 65 ans. Glycémie à 180 mg/dL. Tension artérielle élevée. Non fumeur."
3. **Résultat Attendu :** L'API doit utiliser Qwen2-VL pour lire l'image et extraire les valeurs dans `extracted_features` (`avg_glucose_level: 180`, `age: 65`, `hypertension: 1`).

---

## 🏥 7. Comprendre la Réponse JSON

Une réponse réussie depuis `/predict` aura cette structure :

```json
{
  "request_id": "...",
  "avc_prediction": {
    "avc_type": "AIT_Suspect",
    "risk_score": 85.5,
    "risk_level": "Très élevé",
    "alert_level": "URGENCE"
  },
  "detected_risk_factors": {
    "from_prompt": { ... },
    "from_report": { ... }
  },
  "treatment_guidance": {
    "thrombolysis_eligible": true,
    "recommended_action": "Bilan d'imagerie urgent (IRM/Scanner). Évaluation fenêtre thrombolyse."
  },
  "medical_explanation": "⚠️ Risque d'AIT... Facteurs de risque: âge avancé, 3 signe(s) FAST détecté(s)."
}
```
Si le champ `alert_level` affiche **URGENCE**, c'est que la fusion des modèles (CNN + NLP) a fonctionné correctement !
