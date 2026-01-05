# 🔬 Parasite Egg Detection System with YOLOv8 & SAHI
> Hệ thống phát hiện trứng giun sán tự động sử dụng Deep Learning

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-green)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-red)](https://streamlit.io/)

## 📖 Giới thiệu (Introduction)
Dự án này xây dựng một hệ thống hỗ trợ chẩn đoán y tế tự động, giúp phát hiện và phân loại 4 loại trứng ký sinh trùng đường ruột phổ biến trong ảnh kính hiển vi:
* **Ascaris lumbricoides** (Giun đũa)
* **Trichuris trichiura** (Giun tóc)
* **Hookworm** (Giun móc)
* **Enterobius vermicularis** (Giun kim)

Hệ thống kết hợp sức mạnh của **YOLOv8** để nhận diện nhanh và kỹ thuật **SAHI (Slicing Aided Hyper Inference)** để phát hiện các vật thể nhỏ trong ảnh độ phân giải cao.

![Demo App](assets/demo_app.png)
*(Giao diện ứng dụng Web App)*

## 🚀 Tính năng chính (Key Features)
* ✅ **Phát hiện đa lớp:** Nhận diện đồng thời 4 loại trứng giun.
* ✅ **Hỗ trợ SAHI:** Tự động cắt ảnh lớn (Slicing) để không bỏ sót các trứng nhỏ tí hon.
* ✅ **Web App thân thiện:** Tích hợp Streamlit cho phép tải ảnh, video và soi webcam trực tiếp.
* ✅ **Tiền xử lý ảnh:** Tích hợp CLAHE (Cân bằng sáng) và Sharpening (Làm nét).
### ✨ Các kỹ thuật nâng cao (Advanced Techniques)
Hệ thống tích hợp các công nghệ xử lý ảnh tiên tiến để đối phó với dữ liệu kém chất lượng:
* **CLAHE:** Cân bằng sáng cho ảnh tối/ám màu.
* **Sharpening:** Làm rõ viền vỏ trứng (đặc biệt cho Giun đũa).
* **SAHI:** Cắt ảnh lớn để phát hiện trứng nhỏ (tránh bỏ sót).
* **TTA (Test Time Augmentation):** Tự động xoay/lật ảnh khi dự đoán để tăng độ chính xác.

## 📂 Cấu trúc dự án (Structure)
```text
├── app.py              # Source code Web App
├── models/             # Chứa trọng số mô hình (best.pt)
├── notebooks/          # Code huấn luyện trên Colab
├── report/             # Báo cáo đồ án (PDF/LaTeX)
└── requirements.txt    # Các thư viện cần thiết