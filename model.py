import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import config as cf

def get_model_faster_rcnn():
    """
    Initialise un modèle Faster R-CNN avec un backbone ResNet-50 pré-entraîné, adaptation pour des images en niveaux de gris et un nombre de classes donné.
    """
    # Chargement d'un modèle Faster R-CNN pré-entraîné sur le dataset COCO
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')
    
    #  On récupère les paramètres de la première couche de convolution
    original_conv1 = model.backbone.body.conv1

    #  Adaptation de la première couche de convolution pour accepter 1 canal (Niveaux de gris)
    model.backbone.body.conv1 = torch.nn.Conv2d(
        in_channels=1, # On change en 1 canal au lieu de 3
        # On remet les anciens paramètres
        out_channels=original_conv1.out_channels,
        kernel_size=original_conv1.kernel_size,
        stride=original_conv1.stride,
        padding=original_conv1.padding,
        bias=original_conv1.bias is not None
    )
    
    # Copie des poids (somme des 3 canaux convertie en 1 canal) sans recalculer les gradients car c'est une modification manuelle in place hors entraînement.
    with torch.no_grad():
        model.backbone.body.conv1.weight[:] = original_conv1.weight.sum(dim=1, keepdim=True)
    
    # Modification de la tête de prédiction (Box Predictor). La dernière couche du modèle est configurée pour reconnaître 91 classes, mais nous n'en avons que 2 (background et pneumonia)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, cf.NUM_CLASSES)

    # Adaptation du transformateur interne du modèle pour 1 canal en prenant la moyenne et l'écart type du canal rouge
    model.transform.image_mean = [0.485]
    model.transform.image_std = [0.229]
    
    return model

def load_trained_model_faster_rcnn(checkpoint_path):
    """Retourne le modèle en phase d'évaluation pour l'inférence"""
    # Récupération des paramètres optimaux de notre modèle obtenus après l'entrainement
    checkpoint = torch.load(checkpoint_path, map_location=cf.DEVICE, weights_only=False)
    # Récupération de l'architecture squelette du Faster R-CNN avec poids initiaux
    model = get_model_faster_rcnn()
    # Injection des poids optimisés du fichier .pth
    model.load_state_dict(checkpoint['model_state_dict'])
    # Envoi du modèle sur le GPU
    model.to(cf.DEVICE)
    # Passage en mode évaluation pour l'inférence
    model.eval()
    return model