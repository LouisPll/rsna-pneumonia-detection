import os
import numpy as np
import cv2
import pydicom
import torch
from torch.utils.data import Dataset
import config as cf
from pycocotools.coco import COCO
import pandas as pd
from sklearn.model_selection import train_test_split

def get_train_test_split():
    # Chargement des données
    df_labels = pd.read_csv(cf.TRAIN_LABELS_PATH)
    df_info = pd.read_csv(cf.CLASS_INFO_PATH)
    df_full = pd.merge(df_labels, df_info, on="patientId").drop_duplicates().reset_index(drop=True)
    
    # On ne conserve que les colonnes diagnostiques au niveau patient unique
    df_unique = df_full[["patientId", "Target", "class"]].drop_duplicates(subset=["patientId"]).copy()

    # Calcul du nombre de boîtes par patient
    box_counts = df_full[df_full["Target"] == 1].groupby("patientId").size()

    # Ajout d'une colonne indiquant le nombre de boites
    df_unique["nb_boxes"] = df_unique["patientId"].map(box_counts).fillna(0).astype(int)

    # Regroupement des cas de 3 et 4 boîtes pour éviter les classes vides au split
    df_unique["nb_boxes_strat"] = df_unique["nb_boxes"].apply(lambda x: "3+" if x >= 3 else str(x))

    # Clé de stratification croisée
    df_unique["strat_key"] = df_unique["class"] + "_" + df_unique["nb_boxes_strat"]

    # Découpage stratifié au niveau patient unique
    train_unique, _ = train_test_split(
        df_unique, 
        test_size=0.20, 
        stratify=df_unique["strat_key"], 
        random_state=42
    )

    # Attribution du split en vérifiant si le patientId est dans le set d'entraînement
    df_unique["split"] = np.where(df_unique["patientId"].isin(train_unique["patientId"]), "train", "val")

    # Propagation du split vers le dataframe principal
    df_full["split"] = df_full["patientId"].map(df_unique.set_index("patientId")["split"])

    # Séparation finale et nettoyage de la colonne temporaire 'split'
    df_train = df_full[df_full["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    df_val = df_full[df_full["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)

    return df_train, df_val



class RSNAPneumoniaDatasetFasterRCNN(Dataset):
    """Héritage de la classe Dataset de Pytorch"""
    def __init__(self, dataframe, image_dir,is_test = False, transforms=None):
        """
        Initialise le dataset personnalisé pour la détection de pneumonie RSNA.
        
        Arguments:
            dataframe : DataFrame contenant les métadonnées et les boîtes.
            image_dir : Chemin vers le dossier contenant les fichiers DICOM.
            is_test : Permet de passer la classe en phase de test.
            transforms : permet d'appliquer des transformations sur les images (uniquement sur le train).
        """
        self.df = dataframe
        self.image_dir = image_dir
        self.is_test = is_test 
        self.transforms = transforms       
        
        # On liste les patients uniques pour que chaque index du Dataset corresponde à un patient unique
        self.patient_ids = self.df["patientId"].unique()

        # Création de l'objet COCO pour l'évaluation (Utilisable uniquement en phase d'entrainement)
        if not self.is_test:
            self.coco = self._create_coco_format()
        else:
            self.coco = None

    def _create_coco_format(self):
        """Crée une structure adaptée au CocoEvaluator en mémoire à partir du DataFrame au lieu d'un fichier JSON qui serait trop long à ouvrir et fermer."""
        # Initialisation d'un dictionnaire au format attendu par l'API COCO
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": "opacity"}]
        }

        # Initialisation du compteur global pour identifier chaque boîte de manière unique
        ann_id = 1
        # Parcours de chaque patient unique (idx servira d'identifiant d'image unique : image_id)
        for idx, patient_id in enumerate(self.patient_ids):
            # Extraction des lignes du DataFrame correspondant à ce patient spécifique
            patient_rows = self.df[self.df["patientId"] == patient_id]

            # Enregistrement des métadonnées de l'image dans le format COCO
            coco_data["images"].append({
                "id": idx,
                "file_name": f"{patient_id}.dcm",
                "height": cf.IMG_SIZE,
                "width": cf.IMG_SIZE
            })

            # Parcours des boîtes associées à ce patient
            for _, row in patient_rows.iterrows():
                # Filtrage des patients positifs
                if row["Target"] == 1:
                    # Récupération des coordonnées brutes d'origine sur l'image non redimensionnée
                    x, y, w, h = row["x"], row["y"], row["width"], row["height"]
                    # Calcul du ratio de mise à l'échelle
                    scale = cf.IMG_SIZE / cf.ORIGINAL_SIZE

                    # Modification des coordonnées et dimensions de la boîte pour le format redimensionné  
                    xmin = x * scale
                    ymin = y * scale
                    xmax_box = w * scale
                    ymax_box = h * scale

                    # Ajout de l'annotation au format COCO
                    coco_data["annotations"].append({
                        "id": ann_id,
                        "image_id": idx, # Fait le lien relationnel avec l'image courante
                        "category_id": 1, # ID de la classe unique ("opacity")
                        "bbox": [xmin, ymin, xmax_box, ymax_box], # Format [x, y, largeur, hauteur]
                        "area": xmax_box * ymax_box, # Surface de la boîte (pour la mAP)
                        "iscrowd": 0 # Objet individuel distinct 
                    })

                    # Incrémentation de l'identifiant pour la boîte suivante
                    ann_id += 1

        # Instanciation de l'objet COCO officiel, qui était normalement prévu pour lire un fichier JSON externe
        coco_api = COCO()

        # on injecte directement notre dictionnaire Python en RAM dans l'attribut .dataset de l'objet
        coco_api.dataset = coco_data

        # Construction des index internes de l'objet COCO (liens entre images et annotations)
        coco_api.createIndex()

        # Retourne l'objet COCO que le CocoEvaluator pourra interroger directement
        return coco_api

    def __len__(self):
        """Retourne le nombre total d'échantillons (patients uniques) dans le dataset. A dû être définie car absente de la classe Dataset."""
        return len(self.patient_ids)

    def __getitem__(self, idx):
        """
        Charge la radio DICOM du patient à l'index donné, la normalise et prépare ses boîtes.

        Prend en argument l'index du patient dans self.patient_ids.

        Retourne l'image convertie en tenseur (1, H, W) et le dictionnaire target (boîtes, labels, id) en train/validation.
        En mode test, retourne l'image et le patient_id à la place du target.
        """
        # Récupération de l'identifiant patient
        patient_id = self.patient_ids[idx]
        # Extraction des lignes du DataFrame correspondant à ce patient spécifique
        patient_rows = self.df[self.df["patientId"] == patient_id]
        
        # Chargement de l'image DICOM
        img_path = os.path.join(self.image_dir, f"{patient_id}.dcm") # Chemin d'accès du fichier DICOM
        dcm_data = pydicom.dcmread(img_path) # Lecture de la radio en utilisant pydicom
        image = dcm_data.pixel_array.astype(np.float32) # Conversion de la matrice de pixels en float32
        
        # Normalisation de l'image entre 0 et 1
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        
        # Redimensionnement de base à la taille cible
        image_resized = cv2.resize(image, (cf.IMG_SIZE, cf.IMG_SIZE))

        # Initialisation des listes pour stocker les boîtes englobantes et leurs classes associées
        boxes = []
        labels = []

        # Vérification de la présence de la colonne 'Target' (absente du dataframe en phase de test)
        has_target = "Target" in patient_rows.columns

        # Parcours des lignes associées au patient (chaque ligne représente une boîte ou un cas sain)
        for _, row in patient_rows.iterrows():
            # On traite uniquement les lignes d'opacités
            if has_target and row["Target"] == 1:
                # Récupération des coordonnées brutes d'origine sur l'image non redimensionnée
                x, y, w, h = row["x"], row["y"], row["width"], row["height"]
                # Calcul du ratio de mise à l'échelle
                scale = cf.IMG_SIZE / cf.ORIGINAL_SIZE

                # Modification des coordonnées et dimensions de la boîte pour le format redimensionné  
                xmin = x * scale
                ymin = y * scale
                xmax = (x + w) * scale
                ymax = (y + h) * scale

                # Enregistrement de la boîte redimensionnée et affectation du label de classe
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(1)

        # Application d'Albumentations si des transformations sont fournies
        if self.transforms is not None and not self.is_test:
            # Application des augmentations simultanément sur les images et les boites
            transformed = self.transforms(image=image_resized, bboxes=boxes, labels=labels)
            # Récupération des modifications depuis le dictionnaire retourné par Albumentations
            image_augmented = transformed['image'] 
            boxes = transformed['bboxes']
            labels = transformed['labels']
        else:
            # On convertit manuellement en tenseur PyTorch format (1, H, W)
            image_augmented = torch.tensor(image_resized, dtype=torch.float32).unsqueeze(0)

        # Rien à formater en mode test on peut return
        if self.is_test:
            return image_augmented, patient_id

        # Formatage des boîtes en Tenseurs PyTorch
        if len(boxes) > 0:
            # Conversion des listes en tenseurs PyTorch avec les types de données requis par le modèle
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
        else:
            # Gestion des cas sains : création de tenseurs vides de dimensions compatibles
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        # Dictionnaire cible standard attendu par Torchvision pour Faster R-CNN
        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "orig_size": torch.tensor([cf.IMG_SIZE, cf.IMG_SIZE], dtype=torch.int64)
        }
        
        return image_augmented, target

def create_batch(batch):
    """
    Regroupe une liste d'échantillons du Dataset en un mini-lot exploitable par le modèle de détection.
    Fonctionne pour train et test.
    """
    # On sépare les images et le reste (soit un dictionnaire target, soit un patient_id)
    images = [item[0] for item in batch]
    second_elements = [item[1] for item in batch]
    
    # Empile toutes les images en un seul tenseur (Batch_Size, 1, H, W)
    images = torch.stack(images, dim=0)
    
    # On retourne les images empilées, et le deuxième élément (soit un dictionnaire target, soit un patient_id)
    return images, second_elements