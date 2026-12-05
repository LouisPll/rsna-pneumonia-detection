import torch
from coco_eval import CocoEvaluator
import utils
import config as cf

def calcul_map(model, data_loader):
    """Fonction de calcul du score mAP"""
    model.eval() # Passage du modèle en mode évaluation
    # Initialisation d'un journal de métriques pour suivre l'avancement de la validation
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Validation:"
    
    # Définition du type d'évaluation (ici pour les boîtes englobantes / "bbox")
    iou_types = ["bbox"]
    # Instanciation de l'évaluateur COCO officiel de Torchvision en lui passant l'objet COCO de référence structuré dans le Dataset
    evaluator = CocoEvaluator(data_loader.dataset.coco, iou_types)

    # Désactivation du calcul des gradients (Accélère les calculs)
    with torch.no_grad():
        # Parcours de chaque batch du DataLoader de validation avec un affichage régulier (tous les 100 batches)
        for images, targets in metric_logger.log_every(data_loader, 100, header):
            # Transfert des images sur le GPU
            images = list(img.to(cf.DEVICE) for img in images)
            
            # En mode eval(), le modèle renvoie une liste de dictionnaires avec les prédictions : [{'boxes': tensor, 'scores': tensor, 'labels': tensor}, ...]
            predictions = model(images)
            
            # Déplacement des prédictions sur le CPU pour l'évaluation comme attendu par PyTorch
            predictions = [{k: v.to("cpu") for k, v in t.items()} for t in predictions]
            
            # Association des prédictions aux IDs de l'évaluateur
            res = {target["image_id"].item(): pred for target, pred in zip(targets, predictions)}

            # Enregistrement et centralisation des prédictions du batch dans l'évaluateur
            evaluator.update(res)
            
    # Synchronisation des résultats si multi-GPU (Ne fait rien dans notre cas mais obligatoire)
    evaluator.synchronize_between_processes()
    # Calcul et agrégation de toutes les métriques de performance (comparaison des prédictions aux vérités terrain)
    evaluator.accumulate()
    # Affichage du rapport tabulaire officiel COCO dans la console (pour un suivi détaillé par catégorie)
    evaluator.summarize()
    # Récupération du tableau des 10 indicateurs de performance COCO via l'attribut .stats
    metric_stats = evaluator.coco_eval['bbox'].stats
    # Extraction du mAP global de référence (indice 0 : mAP calculé sur une plage d'IoU de 0.50 à 0.95)
    mean_ap = metric_stats[0] 
    
    return mean_ap

def format_prediction_string_faster_rcnn(boxes, scores, threshold):
    """Formatage des prédictions suivant le format attendu sur Kaggle"""
    result = []
    
    # Calcul du facteur pour remettre à l'échelle d'origine
    scale_factor = cf.ORIGINAL_SIZE / cf.IMG_SIZE

    # Parcours de chaque boîte englobante et de son score de confiance associé
    for box, score in zip(boxes, scores):
        # On garde les prédictions dépassant notre seuil de confiance
        if score >= threshold:
            # Conversion du tenseur PyTorch en liste Python pour extraire les coordonnées
            xmin, ymin, xmax, ymax = box.tolist()

            # Remise à l'échelle des coordonnées
            xmin = xmin * scale_factor
            ymin = ymin * scale_factor
            xmax = xmax * scale_factor
            ymax = ymax * scale_factor

            # Conversion au format attendu par Kaggle ( [xmin, ymin, width, height])
            width = xmax - xmin
            height = ymax - ymin

            # Formatage de la chaîne (score arrondi à 4 décimales, coordonnées et dimensions arrondies à 1 décimale) et ajout de la boîte validée à la liste des résultats du patient
            result.append(f"{score:.4f} {xmin:.1f} {ymin:.1f} {width:.1f} {height:.1f}")

    # Concaténation des prédictions d'un même patient en une seule chaîne
    return " ".join(result)