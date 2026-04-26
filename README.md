# 🚀 Production Image Classification API with FastAPI & Hugging Face

This project demonstrates how to build a **production-ready image classification system** using modern deep learning models from the Hugging Face ecosystem, served via a FastAPI backend.

We fine-tune multiple vision models on a subset of the **Food-101 dataset** and deploy them as independent API endpoints for real-time inference.

---

## 📌 Overview

The system provides:

* ✅ Fine-tuned deep learning models for image classification
* ✅ REST API for real-time predictions
* ✅ Multiple model endpoints for comparison and flexibility
* ✅ Robust input validation and error handling
* ✅ Clean and scalable project structure for deployment

---

## 🧠 Models Used

We fine-tuned the following architectures:

* ResNet-34
* ResNet-50
* ViT (Vision Transformer) – `vit-base-patch16-224`

All models are trained on a subset of the **Food-101 dataset**.

---

## ⚙️ Tech Stack

* **Backend:** FastAPI
* **Deep Learning:** Hugging Face Transformers
* **Image Processing:** PIL
* **Training:** PyTorch + Trainer API

---


## 🔐 Environment Setup

Create a `.env` file in the root directory:

```
HF_TOKEN=your_huggingface_token
```

This token is used to:

* Download datasets faster
* Access Hugging Face Hub resources

---

## 🚀 Running the API

```bash
uvicorn main:app --reload
```

The API will be available at:

```
http://127.0.0.1:8000
```

Interactive docs:

```
http://127.0.0.1:8000/docs
```

---

## ✅ Features

* ✔️ Real-time inference
* ✔️ Top-1 prediction with confidence score
* ✔️ Input validation (file type & corrupted images)
* ✔️ Error handling with proper HTTP status codes

