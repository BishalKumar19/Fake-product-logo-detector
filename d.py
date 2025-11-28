import cv2
import os
import numpy as np

BRANDS = ["Nike", "Adidas", "Puma", "RedTape"]

def load_logo_features(dataset_path="dataset/real"):
    orb = cv2.ORB_create(nfeatures=1000)
    brand_features = {}

    for brand in BRANDS:
        folder = os.path.join(dataset_path, brand)
        descriptors_list = []

        if not os.path.exists(folder):
            continue

        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path, 0)
            if img is None:
                continue

            keypoints, descriptors = orb.detectAndCompute(img, None)
            if descriptors is not None:
                descriptors_list.append(descriptors)

        if descriptors_list:
            brand_features[brand] = np.vstack(descriptors_list)

    return brand_features, orb


def match_logo(frame, brand_features, orb, match_threshold=15):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp_frame, des_frame = orb.detectAndCompute(gray, None)

    if des_frame is None:
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    best_brand = None
    best_score = 0

    for brand, ref_des in brand_features.items():
        matches = bf.knnMatch(des_frame, ref_des, k=2)
        
        # Apply Lowe's ratio test
        good = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append(m)

        score = len(good)

        if score > best_score:
            best_score = score
            best_brand = brand

    if best_score >= match_threshold:
        return best_brand
    else:
        return None


def scan_logo():
    print("Loading dataset brand features...")
    brand_features, orb = load_logo_features()

    print("Starting webcam...")
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detected_brand = match_logo(frame, brand_features, orb)

        if detected_brand:
            cv2.putText(frame, f"Detected: {detected_brand}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 3)

        cv2.imshow("Logo Scanner", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break  # ESC to exit

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    scan_logo()
