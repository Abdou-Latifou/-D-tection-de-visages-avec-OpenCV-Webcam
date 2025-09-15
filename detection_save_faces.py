import cv2
import os

# -----------------------------
# 1️⃣ Préparer le dossier de sauvegarde
# -----------------------------
save_dir = "detected_faces"
os.makedirs(save_dir, exist_ok=True)

# -----------------------------
# 2️⃣ Charger le modèle DNN pour détection de visage
# -----------------------------
modelFile = "res10_300x300_ssd_iter_140000_fp16.caffemodel"
configFile = "deploy.prototxt"
net = cv2.dnn.readNetFromCaffe(configFile, modelFile)

# -----------------------------
# 3️⃣ Ouvrir la webcam
# -----------------------------
cap = cv2.VideoCapture(0)
frame_count = 0  # compteur pour nommer les images

if not cap.isOpened():
    print("❌ Impossible d'ouvrir la webcam")
    exit()

print("✅ Webcam ouverte. Appuie sur 'q' pour quitter.")

# -----------------------------
# 4️⃣ Boucle principale
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Impossible de lire la frame")
        break

    h, w = frame.shape[:2]

    # Préparer l'image pour le modèle DNN
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    faces_detected = False

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.6:  # seuil de confiance
            faces_detected = True
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            (x1, y1, x2, y2) = box.astype("int")
            
            # Dessiner rectangle sur le visage
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Visage", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # -----------------------------
            # 5️⃣ Sauvegarder le visage recadré
            # -----------------------------
            face_crop = frame[y1:y2, x1:x2]
            frame_count += 1
            filename = os.path.join(save_dir, f"face_{frame_count}.jpg")
            cv2.imwrite(filename, face_crop)
            print(f"✅ Image sauvegardée : {filename}")

    # Afficher la vidéo en direct
    cv2.imshow("Detection visage", frame)

    # Quitter avec 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("👋 Fermeture de la fenêtre...")
        break

# -----------------------------
# 6️⃣ Libérer ressources
# -----------------------------
cap.release()
cv2.destroyAllWindows()
