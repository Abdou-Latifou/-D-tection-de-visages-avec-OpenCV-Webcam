📸 Détection de visages avec OpenCV et Webcam

Ce projet implémente un système simple de détection de visages en temps réel à partir d’une webcam, en utilisant la bibliothèque OpenCV et le module DNN (Deep Neural Network).

🚀 Fonctionnalités

Capture vidéo en temps réel depuis la webcam.

Détection automatique des visages avec un modèle pré-entraîné (res10_300x300_ssd_iter_140000_fp16.caffemodel).

Affichage des visages détectés avec un rectangle vert.

Sauvegarde automatique des visages recadrés dans un dossier detected_faces/.

Installer les dépendances :

pip install opencv-python


Télécharger les fichiers du modèle :

deploy.prototxt

res10_300x300_ssd_iter_140000_fp16.caffemodel

Place-les dans le dossier du projet.

▶️ Utilisation

Exécuter le script :

python detection_save_faces.py


La webcam s’ouvre.

Les visages détectés sont encadrés en vert.

Chaque visage est sauvegardé automatiquement dans le dossier detected_faces/.

Appuyer sur q pour quitter.

📂 Structure du projet
AI_Generative/
│── detection_save_faces.py      # Script principal
│── deploy.prototxt              # Fichier de configuration du modèle DNN
│── res10_300x300_ssd_iter_140000_fp16.caffemodel  # Modèle pré-entraîné
│── detected_faces/              # Dossier contenant les visages sauvegardés

📖 Exemple d’utilisation

Surveillance en temps réel.

Collecte d’images de visages pour entraîner un modèle de reconnaissance faciale.

Démonstration de l’usage d’OpenCV avec une webcam.
