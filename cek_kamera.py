import cv2

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    ok, frame = cap.read()
    if ok:
        print(f"Kamera {i}: AKTIF ({frame.shape[1]}x{frame.shape[0]})")
    else:
        print(f"Kamera {i}: tidak ada")
    cap.release()