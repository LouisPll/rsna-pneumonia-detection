# Détection de pneumonie sur radiographies thoraciques — RSNA Pneumonia Detection Challenge

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-RSNA%20Pneumonia-20BEFF?logo=kaggle&logoColor=white)

Détection et localisation des opacités pulmonaires caractéristiques d'une pneumonie sur des radiographies thoraciques DICOM, avec un **Faster R-CNN (ResNet-50 + FPN)** adapté aux images en niveaux de gris et entraîné en PyTorch.

Projet réalisé dans le cadre de l'UE *Introduction au traitement d'images* du **Master 1 Automatique, Robotique — Sorbonne Université**.

<p align="center">
  <img src="assets/prediction_test_1.png" width="32%" alt="Prédiction sur le jeu de test (1)">
  <img src="assets/prediction_test_2.png" width="32%" alt="Prédiction sur le jeu de test (2)">
  <img src="assets/prediction_test_3.png" width="32%" alt="Prédiction sur le jeu de test (3)">
  <br><em>Prédictions du modèle sur des radiographies du jeu de test (boîtes rouges et score de confiance).</em>
</p>

---

## Résultats clés

| Indicateur | Valeur |
|---|---|
| Score Kaggle **privé** (classement final) | **≈ 0,142** (seuil de confiance 0,65) |
| Meilleur score Kaggle public | ≈ 0,119 (seuil 0,55) |
| Position au classement | environ au milieu du leaderboard |
| mAP de validation (COCO, IoU 0,50:0,95) | 0,146 (époque 10) |

Le score Kaggle est la moyenne sur les seuils d'IoU de 0,40 à 0,75 de la précision par image (TP / (TP + FP + FN)).

---

## Le challenge

Le [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) (Radiological Society of North America, 2018) est un problème de **détection d'objets**. Le modèle doit prédire des boîtes englobantes autour des zones infectées.

La difficulté tient à la subtilité des opacités, dont l'interprétation diverge souvent entre radiologues, et à la nécessité de travailler en haute résolution (1024 × 1024).

---

## Démarche

### 1. Analyse exploratoire — [`EDA.ipynb`](EDA.ipynb)

- **26 684 patients**, dont **22,5 %** présentent une pneumonie, et 9 555 boîtes annotées.
- Parmi les négatifs, 44,3 % du jeu de données présente une *autre* anomalie pulmonaire. Ces cas difficiles sont une source de faux positifs.
- La majorité des malades ont 1 ou 2 foyers ; les cas à 3 ou 4 foyers sont rares (< 2,2 %).
- Les boîtes sont majoritairement verticales (ratio w/h médian de 0,69) et couvrent environ 6 % de l'image en médiane. La heatmap cumulée fait apparaître la forme des deux poumons.

<p align="center">
  <img src="assets/eda_distribution_classes.png" width="85%" alt="Répartition des classes et du nombre de foyers">
</p>

<p align="center">
  <img src="assets/radio_0_foyer.png" width="30%" alt="Radiographie normale">
  <img src="assets/radio_1_foyer.png" width="30%" alt="Radiographie avec 1 foyer">
  <img src="assets/radio_3_foyers.png" width="30%" alt="Radiographie avec 3 foyers">
  <br><em>Exemples annotés : 0, 1 et 3 foyers d'opacité.</em>
</p>

<details>
<summary><b>Statistiques géométriques des boîtes (cliquer pour afficher)</b></summary>
<p align="center">
  <img src="assets/eda_statistiques_boites.png" width="100%" alt="Statistiques des boîtes englobantes">
</p>
</details>

### 2. Préparation des données — [`dataset.py`](dataset.py)

- **Découpage train/validation 80/20 au niveau patient**, stratifié sur la combinaison *classe clinique × nombre de foyers* (les cas à 3 foyers ou plus sont regroupés), sans fuite d'un même patient entre les deux ensembles.
- **Dataset PyTorch personnalisé** : lecture DICOM avec `pydicom`, normalisation min-max, augmentation par flip horizontal avec Albumentations.
- **`collate_fn` dédiée** pour former des batchs dont le nombre de boîtes varie d'une image à l'autre.
- **Vérité terrain COCO construite en mémoire** à partir du DataFrame, sans fichier JSON intermédiaire, pour l'évaluation mAP avec `pycocotools`.

### 3. Modèle — [`model.py`](model.py)

Faster R-CNN ResNet-50-FPN pré-entraîné sur COCO (torchvision), adapté au problème :

- **Entrée en niveaux de gris** : la première convolution passe de 3 canaux à 1, en sommant les poids RGB pré-entraînés pour conserver le transfert d'apprentissage.
- **Tête de prédiction** remplacée pour 2 classes (fond et opacité) au lieu des 91 de COCO.
- **Normalisation interne** (moyenne et écart-type) redéfinie pour un seul canal.

### 4. Entraînement — [`train_faster_rcnn.py`](train_faster_rcnn.py)

| Paramètre | Valeur |
|---|---|
| Résolution | 1024 × 1024 (native) |
| Optimiseur | SGD, lr = 0,005, momentum = 0,9, weight decay = 5e-4 |
| Scheduler | StepLR (×0,8 toutes les 5 époques) |
| Batch / époques | 16 / 20 |
| Précision mixte | AMP (`torch.amp`) sur GPU CUDA |
| Sélection | sauvegarde du meilleur checkpoint selon le mAP de validation |

Le code détecte automatiquement l'environnement et choisit le périphérique adapté : GPU CUDA, Apple Silicon (MPS) ou CPU. L'entraînement a été réalisé sur **Google Colab** (GPU CUDA), et l'inférence en local sur un **Mac Apple Silicon** (MPS).

### 5. Inférence et choix du seuil — [`inference_faster_rcnn.py`](inference_faster_rcnn.py)

Les prédictions brutes sont calculées une seule fois sur les 3 000 images de test. Huit fichiers de soumission sont ensuite générés, avec des seuils de confiance de **0,40 à 0,75** ([`submissions/`](submissions)), pour mesurer l'effet du seuil sur le leaderboard.

---

## Résultats

<p align="center">
  <img src="outputs/training_curves.png" width="90%" alt="Courbes d'apprentissage">
  <br><em>Loss d'entraînement et mAP de validation (COCO, IoU 0,50:0,95). Le meilleur modèle est obtenu à l'époque 10.</em>
</p>

<p align="center">
  <img src="assets/kaggle_scores_seuils.png" width="80%" alt="Score Kaggle public et privé selon le seuil">
  <br><em>Score Kaggle public et privé selon le seuil de confiance.</em>
</p>

- La loss d'entraînement décroît régulièrement. Le mAP de validation culmine à l'époque 10 puis diminue, en raison du surapprentissage. Le checkpoint retenu est celui de l'époque 10.
- Le **score privé**, calculé sur davantage d'images, est bien plus stable que le score public. Il est maximal autour d'un **seuil de 0,65**.

### Analyse critique

- **Sur-détection** : certaines boîtes très grandes couvrent tout un poumon, avec un score de confiance élevé.
- **Boîtes imbriquées** : le Non-Maximum Suppression (NMS) ne filtre pas toujours les chevauchements.
- **Sensibilité au contraste** : certaines radiographies du jeu de test sont nettement plus claires ou moins contrastées que celles de l'entraînement.

---

## Pistes d'amélioration

Plusieurs pistes permettraient de corriger les limites relevées ci-dessus.

**Entraînement et post-traitement**

- **Validation croisée** et **recherche d'hyperparamètres avec Optuna**, pour stabiliser l'apprentissage. Elles n'ont pas été mises en œuvre ici à cause du coût de calcul d'un Faster R-CNN.
- **Réglage plus fin des seuils du NMS**, pour mieux filtrer les boîtes imbriquées.

**Architectures alternatives**

| Architecture | Intérêt pour ce challenge |
|---|---|
| **RetinaNet** | Détecteur en une étape avec Focal Loss, adapté au fort déséquilibre entre le fond et les zones pathologiques |
| **Cascade R-CNN** | Plusieurs têtes de prédiction successives, à seuils d'IoU croissants, pour affiner la précision des boîtes |
| **U-Net** | Segmentation pixel par pixel. Piste explorée, mais le passage du masque aux boîtes demande un post-traitement complexe |
| **YOLO** | Très rapide, mais optimisé pour des contours nets : moins adapté aux opacités diffuses |
| **DETR / Swin Transformer** | Détection end-to-end par attention globale, mais très gourmande en données et en calcul |

---

## Structure du dépôt

```
rsna-pneumonia-detection/
├── config.py                 # Chemins (local / Colab), device, hyperparamètres
├── dataset.py                # Split stratifié, Dataset PyTorch, vérité terrain COCO, collate_fn
├── model.py                  # Faster R-CNN adapté (1 canal, 2 classes) et chargement du checkpoint
├── train_faster_rcnn.py      # Boucle d'entraînement, évaluation mAP, sauvegarde, courbes
├── inference_faster_rcnn.py  # Prédictions sur le test et soumissions Kaggle multi-seuils
├── metrics.py                # Calcul du mAP COCO et formatage des prédictions Kaggle
├── coco_eval.py, utils.py    # Utilitaires d'évaluation repris de torchvision
├── EDA.ipynb                 # Analyse exploratoire des données
├── submissions/              # Fichiers de soumission Kaggle (seuils 0,40 → 0,75)
├── outputs/                  # Courbes d'apprentissage
├── assets/                   # Figures du README
└── docs/compte_rendu.pdf     # Rapport détaillé du projet
```

---

## Installation et utilisation

### 1. Environnement

```bash
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Données

Les données ne sont pas incluses et peuvent être téléchargées via la [page Kaggle du challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data). Placez-les ensuite dans `data/` :

```
data/
├── stage_2_train_images/            # Radiographies DICOM d'entraînement
├── stage_2_test_images/             # Radiographies DICOM de test
├── stage_2_train_labels.csv         # patientId, x, y, width, height, Target
├── stage_2_detailed_class_info.csv  # Normal / No Lung Opacity - Not Normal / Lung Opacity
└── stage_2_sample_submission.csv
```

### 3. Entraînement

```bash
python train_faster_rcnn.py
```

Le meilleur modèle est enregistré dans `models/faster_rcnn/faster_rcnn_best_1024.pth`, et les courbes dans `outputs/`.
L'entraînement a été réalisé sur Google Colab. Les chemins Colab se règlent dans `config.py`.

> Les poids entraînés (≈ 315 Mo) ne sont pas versionnés, car ils dépassent la limite de taille de GitHub.

### 4. Inférence et soumissions Kaggle

```bash
python inference_faster_rcnn.py
```

Cette commande génère `submissions/faster_rcnn_submission_1024_<seuil>.csv` pour chaque seuil de 0,40 à 0,75.

---

## Rapport

Le compte rendu complet ([`docs/compte_rendu.pdf`](docs/compte_rendu.pdf)) détaille la méthodologie, la justification des choix d'architecture, les résultats et la discussion. Il s'agit du compte rendu réalisé pour répondre aux exigences de l'UE *Introduction au traitement d'images*.

## Références et crédits

- Données : [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge), Radiological Society of North America / Kaggle.
- S. Ren, K. He, R. Girshick, J. Sun, [*Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*](https://arxiv.org/abs/1506.01497), 2015.
- `coco_eval.py` et `utils.py` sont repris des [références de détection de torchvision](https://github.com/pytorch/vision/tree/main/references/detection) (licence BSD-3-Clause).

## Auteur

**Louis Plottier**

> *Ce README a été rédigé avec l'aide de Claude (Anthropic), à partir de mon compte rendu et de mon code. Le code, les expériences et l'analyse sont le fruit de mon travail.*
