import config as cf
from torch.utils.data import DataLoader
from dataset import RSNAPneumoniaDatasetFasterRCNN, create_batch, get_train_test_split
from model import get_model_faster_rcnn
from metrics import calcul_map
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import torch
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def main():
    """
    Entraînement du Faster R-CNN
    """
    # Lecture des dataframes train et test
    df_train, df_val = get_train_test_split()

    # Définition des transformations
    train_transform = A.Compose([ # Conteneur d'Albumentations
                        A.HorizontalFlip(p=0.5), # Effectue un retournement horizontal avec une proba de 50%
                        ToTensorV2()], # Convertit l'image en un tenseur PyTorch
                        # Gestion des boites englobantes en donnant le format ainsi que les labels associés
                        bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

    # Pas de transformation sur le dataframe de validation
    val_transform = A.Compose([ToTensorV2()],bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'])) 

    # Instanciation des datasets
    train_dataset = RSNAPneumoniaDatasetFasterRCNN(dataframe=df_train, image_dir=cf.TRAIN_IMAGES_DIR, transforms=train_transform)
    test_dataset = RSNAPneumoniaDatasetFasterRCNN(dataframe=df_val, image_dir=cf.TRAIN_IMAGES_DIR, transforms=val_transform)

    # Création des DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=cf.BATCH_SIZE, shuffle=True, collate_fn=create_batch, num_workers=cf.NUM_WORKERS)
    test_loader = DataLoader(test_dataset,batch_size=cf.BATCH_SIZE,shuffle=False,collate_fn=create_batch,num_workers=cf.NUM_WORKERS)   

    # Création du modèle
    model = get_model_faster_rcnn()

    # Déplacement du modèle sur le GPU
    model.to(cf.DEVICE)

    # Récupération des poids et des biais actifs (requires_grad=True) pour l'optimiseur
    params = [p for p in model.parameters() if p.requires_grad]

    # Méthode d'optimisation avec Stochastic Gradient Descent
    optimizer = torch.optim.SGD(params, # Poids et biais définis précédemment que nous allons modifier
                                lr=0.005, # Pas d'apprentissage initial
                                momentum=0.9, # Inertie de la descente de gradient
                                weight_decay=0.0005 # Poids de la régularisation L2
                                )

    # Le scheduler permet de réduire progressivement le learning rate au fil des époques
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, # Optimiseur défini précédemment
                                                    step_size=5, # Nombre d'époques à attendre avant la réduction du learning rate
                                                    gamma=0.8 # Facteur de multiplication du learning rate
                                                    )

    # Scaler pour le Mixed Precision (accélération GPU & gain VRAM)
    scaler = torch.amp.GradScaler('cuda') if cf.DEVICE.type == 'cuda' else None

    # Initialisation des listes de suivi des métriques
    train_loss_history = [] # Valeur de la loss sur le train
    mAP_history = []  # mAP de validation
    best_map = 0.0 # Sauvegarde du meilleur score map

    for epoch in range(cf.NUM_EPOCHS):
        # Passage du modèle en mode entrainement
        model.train()
        epoch_loss = 0.0

        print(f"\nDébut de l'époque [{epoch + 1}/{cf.NUM_EPOCHS}]")

        # Parcours des batchs de données fournis par le DataLoader
        for batch_idx, (images, targets) in enumerate(train_loader):
            if batch_idx % 200 == 0:
                print(f"[Époque {epoch + 1}] Traitement du batch {batch_idx}/{len(train_loader)}...")

            # Transfert des images sur GPU
            images = list(image.to(cf.DEVICE) for image in images)
            # Transfert de chaque dictionnaire de cibles sur le GPU
            targets = [{k: v.to(cf.DEVICE) for k, v in t.items()} for t in targets]

            # Remise à zéro des gradients accumulés lors de l'itération précédente
            optimizer.zero_grad()

            if scaler is not None:
                # Contexte de précision mixte (FP16/FP32) pour accélérer les calculs et économiser la VRAM
                with torch.amp.autocast('cuda'):
                    # Récupération du dictionnaire renvoyé par le modèle contenant plusieurs losses
                    loss_dict = model(images, targets)
                    # Somme des pertes pour avoir la perte globale du batch
                    losses = sum(loss for loss in loss_dict.values())

                # Rétropropagation avec mise à l'échelle (pour éviter les underflows de gradient en FP16)
                scaler.scale(losses).backward()
                # Mise à jour des poids par l'optimiseur avec le scaler
                scaler.step(optimizer)
                # Mise à jour du facteur d'échelle du scaler pour l'époque suivante
                scaler.update()
            else:
                # Entraînement standard en précision complète (FP32) si pas de GPU CUDA ou de scaler                 
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                losses.backward()
                optimizer.step()

            # Accumulation de la loss du batch actuel pour calculer la moyenne de l'époque
            epoch_loss += losses.item()

        # Calcul de la loss moyenne de l'époque et ajout dans la liste de suivi
        avg_epoch_loss = epoch_loss / len(train_loader)
        train_loss_history.append(avg_epoch_loss)
        print(f"Fin du train pour l'époque {epoch + 1} (Loss moyenne : {avg_epoch_loss:.4f}). Lancement de la validation (mAP)...")

        # Évaluation mAP sur le set de validation
        with torch.no_grad():
            current_map = calcul_map(model, test_loader)
        mAP_history.append(current_map)
        print(f"mAP de l'époque {epoch + 1} : {current_map:.4f}")

        # Mise à jour du learning rate scheduler
        lr_scheduler.step()

        # Sauvegarde du meilleur modèle si nouveau meilleur score
        if current_map > best_map:
            best_map = current_map
            best_model_path = cf.FASTER_RCNN_MODELS / f"faster_rcnn_best_{cf.IMG_SIZE}.pth"
            # Structuration de la sauvegarde
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss_history': train_loss_history,
                'mAP_history': mAP_history,
                'mAP': current_map
            }
            torch.save(checkpoint, best_model_path)
            print(f"Nouveau meilleur modèle sauvegardé (mAP : {best_map:.4f}) : {best_model_path}")

    print("\nEntraînement terminé avec succès !")

    # Visualisation et sauvegarde des courbes d'apprentissage
    plt.figure(figsize=(12, 5))

    # Graphique 1 : Loss d'entraînement
    plt.subplot(1, 2, 1)
    plt.plot(range(1, cf.NUM_EPOCHS + 1), train_loss_history, marker='o', color='tab:blue')
    plt.title("Évolution de la Loss (Train)")
    plt.xlabel("Époques")
    plt.ylabel("Loss moyenne")
    plt.grid(True)

    # Graphique 2 : mAP de validation
    plt.subplot(1, 2, 2)
    plt.plot(range(1, cf.NUM_EPOCHS + 1), mAP_history, marker='s', color='tab:orange')
    plt.title("Évolution du mAP (Validation)")
    plt.xlabel("Époques")
    plt.ylabel("mAP @[0.5:0.95]")
    plt.grid(True)

    plt.tight_layout()
    
    # Sauvegarde du graphique
    plot_path = cf.OUTPUT_DIR / f"training_curves_train_faster_rcnn_{cf.IMG_SIZE}.png"
    plt.savefig(plot_path)
    plt.show()

if __name__ == "__main__":
    main()
