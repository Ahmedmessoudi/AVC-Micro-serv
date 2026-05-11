import json

with open("colab_training_pipeline.ipynb", "r", encoding="utf-8") as f:
    notebook = json.load(f)

# Cell 4 (index 4) is XGBoost
xgb_source = notebook["cells"][4]["source"]
for i, line in enumerate(xgb_source):
    if "model_xgb = XGBClassifier" in line:
        xgb_source[i] = "    model_xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, scale_pos_weight=sum(y_train == 0) / sum(y_train == 1), eval_metric='logloss')\n"
    elif "print(f\"✅ XGBoost F1-Score:" in line:
        xgb_source.insert(i+1, "    print(\"\\nRapport Détaillé XGBoost :\\n\", classification_report(y_test, y_pred))\n")
        break

# Cell 8 (index 8) is CNN training loop
cnn_source = notebook["cells"][8]["source"]
for i, line in enumerate(cnn_source):
    if "best_val_acc = 0.0" in line:
        cnn_source[i] = "    best_val_f1 = 0.0\n"
    elif "print(f\"\\n🔥 Démarrage" in line:
        cnn_source[i] = "    print(f\"\\n🔥 Démarrage de l'entraînement sur {DEVICE} (Optimisation F1-Score)...\\n\")\n"
    elif "val_loss, val_correct = 0, 0" in line:
        cnn_source[i] = "        val_loss = 0\n        all_val_preds = []\n        all_val_labels = []\n"
    elif "val_correct += torch.sum(preds == labels.data)" in line:
        cnn_source[i] = "                all_val_preds.extend(preds.cpu().numpy())\n                all_val_labels.extend(labels.cpu().numpy())\n"
    elif "v_acc = val_correct.double() / val_size" in line:
        cnn_source[i] = "        v_acc = accuracy_score(all_val_labels, all_val_preds)\n        v_f1 = f1_score(all_val_labels, all_val_preds, average='weighted')\n"
    elif "print(f\"Epoch {epoch+1:02d}/{EPOCHS}" in line:
        cnn_source[i] = "        print(f\"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f} Acc: {v_acc:.4f} ⭐ F1: {v_f1:.4f}\")\n"
    elif "if v_acc > best_val_acc:" in line:
        cnn_source[i] = "        if v_f1 > best_val_f1:\n"
    elif "best_val_acc = v_acc" in line:
        cnn_source[i] = "            best_val_f1 = v_f1\n"
    elif "[⭐] Nouveau meilleur modèle sauvegardé !" in line:
        cnn_source[i] = "            print(\"   [⭐] Nouveau meilleur modèle (F1-Score) sauvegardé !\")\n"

with open("colab_training_pipeline.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print("Notebook updated successfully!")
