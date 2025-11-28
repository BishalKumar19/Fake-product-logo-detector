Logo Dataset Generator (Python + OpenCV + Google CSE API)
A fully automated Python tool that downloads brand logo images from the internet and generates real
and augmented (fake) versions for machine learning projects. Uses Google Programmable Search
Engine (CSE) for image scraping and OpenCV/PIL for image augmentation.
Features:
- Automated downloading of brand logos using Google CSE API
- Generates augmented versions: Distortion, Brightness Enhancement, Gaussian Blur
- Creates structured dataset folders
- Ideal for training ML models (logo classification, fake vs real detection)
Project Structure:
build_dataset.py – dataset builder
scan_logo.py – logo scanner
dataset/real/
dataset/fake/
Installation:
pip install opencv-python pillow requests numpy
pip install opencv-contrib-python # if ORB fails
Usage:
python build_dataset.py
python scan_logo.py
Time Complexity:
O(B × N × W × H)
Space Complexity:
O(B × N × W × H)
Objective:
To automate dataset creation for brand logo recognition by downloading, augmenting, and organizing
images.
Abstract:
This project automates the creation of a high-quality brand logo dataset using Google Custom Search
API and OpenCV. Real logo images are downloaded and augmented with distortion, brightness
changes, and blurring to simulate real-world variations. The dataset is organized into brand■wise real
and fake folders for training ML models.
Future Enhancements:
- Add more augmentations
- Train CNN/TFLite models
- Android app for real-time scanning
- YOLO-based detector
