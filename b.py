import os
import cv2
import numpy as np
import requests
from PIL import Image, ImageEnhance

API_KEY = "AIzaSyDBN2PD7IL9aypjB-j3M24mhPXWAVJM0YU"
CSE_ID  = "20875f503bdf9467b"

BRANDS = ["Nike", "Adidas", "Puma", "RedTape"]

def download_google_images(query, api_key, cse_id, limit=10, output_dir="dataset"):
    os.makedirs(output_dir, exist_ok=True)
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "q": query,
        "cx": cse_id,
        "key": api_key,
        "searchType": "image",
        "num": 10
    }
    response = requests.get(url, params=params).json()
    if "items" not in response:
        return
    count = 0
    for item in response["items"]:
        try:
            data = requests.get(item["link"], timeout=5).content
            path = os.path.join(output_dir, f"{query.replace(' ','_')}_{count}.jpg")
            with open(path, "wb") as f:
                f.write(data)
            count += 1
            if count >= limit:
                break
        except:
            pass

def distort_image(image):
    h, w = image.shape[:2]
    src = np.float32([[0,0],[w,0],[0,h]])
    dst = np.float32([[0,0],[int(w*0.9), int(h*0.1)], [int(w*0.1), int(h*0.9)]])
    matrix = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(image, matrix, (w,h))

def brightness(image, factor=1.5):
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    pil = ImageEnhance.Brightness(pil).enhance(factor)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def blur(image):
    return cv2.GaussianBlur(image, (11,11), 5)

def create_fake_versions(img_path, output_dir):
    img = cv2.imread(img_path)
    if img is None:
        return
    base = os.path.splitext(os.path.basename(img_path))[0]
    versions = {
        "distort.jpeg": distort_image(img),
        "bright.jpeg": brightness(img),
        "blur.jpeg": blur(img)
    }
    os.makedirs(output_dir, exist_ok=True)
    for name, variant in versions.items():
        cv2.imwrite(os.path.join(output_dir, f"{base}_{name}"), variant)

def build_dataset():
    for brand in BRANDS:
        real_dir = f"dataset/real/{brand}"
        fake_dir = f"dataset/fake/{brand}"
        os.makedirs(real_dir, exist_ok=True)
        os.makedirs(fake_dir, exist_ok=True)
        download_google_images(f"{brand} logo transparent", API_KEY, CSE_ID, 10, real_dir)
        for img in os.listdir(real_dir):
            create_fake_versions(os.path.join(real_dir, img), fake_dir)

if __name__ == "__main__":
    build_dataset()