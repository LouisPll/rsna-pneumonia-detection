from pathlib import Path
import torch
import os
import psutil

# Résolution et facteur d'échelle
ORIGINAL_SIZE = 1024
IMG_SIZE = 1024
SCALE = IMG_SIZE / ORIGINAL_SIZE

# Détection de l'environnement (Google Colab ou local)
# Utilisé pendant la phase d'entrainement du modèle
IN_COLAB = Path("/content").exists()

# Arborescence dynamique des dossiers
if IN_COLAB:
    # Chemins spécifiques à Google Colab (SSD local pour les images, Drive pour le reste)
    DATA_DIR = Path("/content/dataset_rsna/data")
    MODEL_DIR = Path("/content/drive/MyDrive/RSNAPneumonia/models")
    SUBMISSIONS_DIR = Path("/content/drive/MyDrive/RSNAPneumonia/submissions")
    OUTPUT_DIR = Path("/content/drive/MyDrive/RSNAPneumonia/outputs")
else:
    # Chemins en local
    DATA_DIR = Path("data")
    MODEL_DIR = Path("models")
    SUBMISSIONS_DIR = Path("submissions")
    OUTPUT_DIR = Path("outputs")

# Création automatique des dossiers de sortie
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sous-dossiers et fichiers de données
PROCESSED_DIR = DATA_DIR / f"processed_images_{IMG_SIZE}"
TRAIN_IMAGES_DIR = DATA_DIR / "stage_2_train_images"
TEST_IMAGES_DIR = DATA_DIR / "stage_2_test_images"

TRAIN_LABELS_PATH = DATA_DIR / "stage_2_train_labels.csv"
CLASS_INFO_PATH = DATA_DIR / "stage_2_detailed_class_info.csv"
SAMPLE_LABELS_PATH = DATA_DIR / "stage_2_sample_submission.csv"

# Dossier spécifique pour les checkpoints Faster R-CNN
FASTER_RCNN_MODELS = MODEL_DIR / "faster_rcnn"
FASTER_RCNN_MODELS.mkdir(parents=True, exist_ok=True)

# Gestion du périphérique
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"Périphérique actif : CUDA (GPU Colab)")
    print(f"Modèle GPU : {torch.cuda.get_device_name(0)}")
    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"VRAM Totale : {vram_total:.2f} Go")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Utilisation du GPU Mac (MPS) activée !")
    # Repli transparent sur CPU si un kernel n'est pas compilé pour MPS
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
else:
    DEVICE = torch.device("cpu")
    print("Repli sur le CPU")

# Infos sur la RAM système
ram = psutil.virtual_memory()
print(f"RAM Système : {ram.total / (1024**3):.2f} Go totaux | {ram.available / (1024**3):.2f} Go libres ({ram.percent}% utilisée)")

# Hyperparamètres globaux
SEED = 42
BATCH_SIZE = 16
NUM_CLASSES = 2 # Nombres de classes à prédire (Background et Pneumonia)
NUM_EPOCHS = 20
NUM_WORKERS = 4
