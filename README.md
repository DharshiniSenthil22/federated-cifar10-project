# Federated Learning using Flower and PyTorch on CIFAR-10

## 📌 Project Overview
This project demonstrates Federated Learning using Flower framework and PyTorch.
Multiple clients train a Convolutional Neural Network (CNN) locally on CIFAR-10 data.
The server aggregates client updates using the Federated Averaging (FedAvg) algorithm.

---

## 🧠 Technologies Used
- Python
- PyTorch
- Flower (flwr)
- CIFAR-10 Dataset

---

## 📊 Dataset
CIFAR-10 dataset contains:
- 60,000 color images
- 10 classes
- 32x32 image size

---

## ⚙️ Project Structure

---

## 🚀 How to Run

### 1️⃣ Start Server

### 2️⃣ Start Client 1

### 3️⃣ Start Client 2

---

## 📈 Result
The global model improves across federated rounds.
Loss decreases over rounds, showing successful distributed learning.

---

## 🎓 Conclusion
This project successfully demonstrates Federated Learning using Flower and PyTorch on CIFAR-10 dataset.
The server aggregates client updates without accessing raw data, preserving privacy.
