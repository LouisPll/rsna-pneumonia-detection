import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
import config as cf
from dataset import RSNAPneumoniaDatasetFasterRCNN, create_batch
from metrics import format_prediction_string_faster_rcnn
from model import load_trained_model_faster_rcnn

def main():
    print("Démarrage de l'inférence / génération de la soumission")

    # Récupération des données de test
    submission_df = pd.read_csv(cf.SAMPLE_LABELS_PATH)

    # Dataset en mode test et DataLoader de test
    test_dataset = RSNAPneumoniaDatasetFasterRCNN(dataframe=submission_df, image_dir=cf.TEST_IMAGES_DIR, is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=cf.BATCH_SIZE, shuffle=False, collate_fn=create_batch, num_workers=cf.NUM_WORKERS)

    # Chargement du modèle entraîné
    checkpoint_path = cf.FASTER_RCNN_MODELS / f"faster_rcnn_best_{cf.IMG_SIZE}.pth"
    model = load_trained_model_faster_rcnn(checkpoint_path)

    raw_predictions = {}

    print("Lancement des prédictions")
    # Désactivation du calcul des gradients (on ne modifie pas les poids du modèle en phase d'inférence)
    with torch.no_grad():
        # Parcours du DataLoader de test et affichage de la barre de progression
        for images, batch_patient_ids in tqdm(test_loader):
            # Transfert des images sur le GPU
            images = list(image.to(cf.DEVICE) for image in images)
            # Passage des images dans le modèle. En mode eval, Faster R-CNN renvoie une liste de dictionnaires (boxes, labels, scores) pour chaque image du batch
            outputs = model(images)

            # Association de chaque prédiction à son identifiant patient respectif
            for patient_id, output in zip(batch_patient_ids, outputs):
                # Stockage des boîtes et des scores bruts en ramenant les tenseurs du GPU vers la RAM du CPU
                raw_predictions[patient_id] = {"boxes": output['boxes'].cpu(),"scores": output['scores'].cpu()}

    # Liste de seuils de confiance à tester pour optimiser les performances de détection sur Kaggle
    thresholds_to_test = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]

    for thresh in thresholds_to_test:
        print(f"Génération avec le seuil : {thresh} ...")
        
        predictions_dict = {}
        # Traitement de chaque prédiction brute enregistrée en mémoire
        for patient_id, preds in raw_predictions.items():
            # Formatage des boîtes et scores 
            pred_string = format_prediction_string_faster_rcnn(preds["boxes"], preds["scores"], threshold=thresh)
            predictions_dict[patient_id] = pred_string

        # Copie du dataframe d'exemple et injection des prédictions
        current_submission_df = submission_df.copy()
        current_submission_df['PredictionString'] = current_submission_df['patientId'].map(predictions_dict).fillna("")
        
        # Sauvegarde du fichier
        cf.SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
        submission_path = cf.SUBMISSIONS_DIR / f"faster_rcnn_submission_{cf.IMG_SIZE}_{int(thresh*100)}.csv"
        current_submission_df.to_csv(submission_path, index=False)
        print(f"Fichier généré avec succès : {submission_path}")

    print("\nToutes les soumissions ont été générées avec succès !")

if __name__ == "__main__":
    main()