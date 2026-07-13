# 🦷 Oral Diseases Image Classification

##  Overview

This project aims to classify different oral diseases using deep learning techniques. The goal is to assist in early detection by analyzing dental images.

---

##  Project Workflow

* Data preprocessing and augmentation
* Training using pretrained CNN models
* Model comparison and evaluation
* Selecting the best-performing model
* Deployment using Gradio

---

##  Models Used

Two pretrained models were used and compared:

* Model 1: Baseline CNN
* Model 2: EfficientNet (Best Model)

After comparison, **EfficientNet** was selected as the final model due to better performance.

---

##  Results

* ✅ Test Accuracy: **92%**
* ✅ Strong Recall across all classes
* ✅ Balanced performance overall

---

##  Limitation

The model may sometimes confuse between:

* **Caries**
* **Gingivitis**

Due to their visual similarity.

---

##  Deployment

The model is deployed using **Gradio**, allowing users to upload images and get predictions بسهولة.


---

##  Tech Stack

* Python
* TensorFlow / Keras
* NumPy / Matplotlib
* Gradio

---

##  Future Improvements

* Increase dataset size
* Improve class balance
* Use advanced augmentation techniques
* Try more robust architectures





