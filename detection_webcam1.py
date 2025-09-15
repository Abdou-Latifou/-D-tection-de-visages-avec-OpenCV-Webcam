import cv2

def detection_webcam():
    # Charger le classifieur Haar pour la détection de visages
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Ouvrir la webcam (0 = webcam par défaut)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Erreur : Impossible d’ouvrir la webcam")
        return

    print("✅ Webcam ouverte. Appuie sur 'q' pour quitter.")

    while True:
        # Lire une image de la webcam
        ret, frame = cap.read()
        if not ret:
            print("❌ Impossible de lire la frame")
            break

        # Conversion en niveaux de gris (meilleure performance)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détection des visages
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        # Dessiner un rectangle autour de chaque visage détecté
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Visage", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.9, (0, 255, 0), 2)

        # Afficher la vidéo avec détection
        cv2.imshow('Detection de visages - Webcam', frame)

        # Sortie avec la touche 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Fermeture de la fenêtre...")
            break

    # Libérer les ressources
    cap.release()
    cv2.destroyAllWindows()

# Lancer la détection
if __name__ == "__main__":
    detection_webcam()
