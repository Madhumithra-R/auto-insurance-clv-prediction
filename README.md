# Auto Insurance Customer Lifetime Value Prediction

An end-to-end Machine Learning project that predicts **Customer Lifetime Value (CLV)** using customer demographics, insurance policies, vehicle details, and claim history.

## 🎯 Problem Statement

Insurance companies need to identify high-value customers to improve customer retention, marketing strategies, and business planning.

This project uses Machine Learning to estimate customer lifetime value and support data-driven business decisions.

## 💡 Solution

Built a predictive ML pipeline with Exploratory Data Analysis, feature engineering, model comparison, and a Flask REST API for real-time predictions.

## 📊 Dataset
- 9,134 records
- 24 features
- No missing or duplicate records

## 🤖 Model Performance

| Model | RMSE | R² |
|---|---:|---:|
| Linear Regression | ~6,777 | 0.265 |
| Random Forest | ~4,054 | 0.910 |
| Tuned Random Forest | ~4,045 | 0.911 |
| Tuned XGBoost | ~4,150 | 0.908 |

**Best Model:** Tuned Random Forest

## 🌐 Live API

- **Deployment:** https://auto-insurance-clv-prediction.onrender.com/
- **Prediction:** `POST /predict`
- **Testing:** Successfully tested using Postman (200 OK).

Example response:

```json
{
  "predicted_clv": 12864.72
}
```

## 🛠️ Tech Stack

Python | Pandas | NumPy | Scikit-learn | XGBoost | Matplotlib | Seaborn | Flask | REST API | Postman | Render

## ⚙️ Run Locally

```bash
git clone https://github.com/Madhumithra-R/auto-insurance-clv-prediction.git

cd auto-insurance-clv-prediction

pip install -r requirements.txt

python train.py

python app.py
```

API runs at `http://127.0.0.1:5000`.

## 👩‍💻 Author

**Madhumithra R.**

[GitHub](https://github.com/Madhumithra-R) | [LinkedIn](https://linkedin.com/in/madhumithra-r)
