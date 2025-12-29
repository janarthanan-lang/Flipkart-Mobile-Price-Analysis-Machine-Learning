# Mobile Phone Price Analysis - Project Summary

## 📱 Project Overview
A complete data science project analyzing Flipkart mobile phone data using **unsupervised learning (K-Means clustering)** and **supervised learning (5 classification models)** with deployment.

---

## 📊 Dataset
- **Source**: Flipkart mobile phones (web scraping)
- **Records**: 466 phones
- **Features**: Brand, Model, Storage, Price (₹), Rating (★), Discount (%)
- **File**: `data/mobiles_cleaned.csv`

---

## 🔄 Project Workflow

### 1. **Data Cleaning & EDA**
- ✅ Removed duplicates and invalid entries
- ✅ Standardized formats (price, rating, discount)
- ✅ Extracted Brand, Model, Storage from product names
- ✅ 8+ exploratory visualizations

### 2. **Unsupervised Learning - K-Means Clustering**
- **Algorithm**: K-Means (k=4)
- **Features**: Price, Rating, Discount, Storage
- **Output**: `data/mobiles_with_clusters.csv`

| Cluster | Size | Avg Price | Rating | Type |
|---------|------|-----------|--------|------|
| 0 | 132 | ₹9,796 | 4.11★ | **Budget** |
| 1 | 140 | ₹27,164 | 4.39★ | **Premium** |
| 2 | 166 | ₹17,073 | 4.36★ | **Mid-Range** |
| 3 | 28 | ₹101,999 | 4.62★ | **Luxury** |

### 3. **Supervised Learning - Classification**
**Target**: Price Category (Low/Medium/High)

**Models Trained**:
1. **Logistic Regression** - 90.7% accuracy
2. **SVC** - 86.8% accuracy
3. **KNN** - 88.4% accuracy
4. **Random Forest** - 95.3% accuracy
5. **XGBoost** - **96.1% accuracy** ⭐ (Best)

**Test Set**: 80/20 train-test split (129 test samples)

### 4. **Hyperparameter Tuning**
- **RandomForest**: GridSearchCV → Best params: `n_estimators=100, max_depth=10, min_samples_split=2`
- **XGBoost**: GridSearchCV → Best params: `learning_rate=0.1, max_depth=6, n_estimators=50`
- **Saved Model**: `models/best_random_forest.pkl`

### 5. **Model Deployment**
- **Platform**: Streamlit web app
- **File**: `app.py`
- **Features**:
  - 📊 Model performance comparison
  - 🔮 Single prediction interface
  - 📈 Batch CSV prediction
  - 📥 Download predictions

**Run**: `streamlit run app.py` → http://localhost:8501

---

## 📁 Project Structure
```
Capstone_Project/
├── Mobiles.ipynb                          # Main notebook
├── app.py                                 # Streamlit deployment
├── requirements.txt                       # Dependencies
├── PROJECT_SUMMARY.md                     # This file
├── data/
│   ├── mobiles.csv                       # Raw data
│   ├── mobiles_cleaned.csv               # Cleaned data
│   └── mobiles_with_clusters.csv         # Data with clusters
└── models/
    ├── best_random_forest.pkl            # Saved RF model
    └── supervised_model_checkpoint.pkl   # All 5 models
```

---

## 🛠️ Technologies Used
- **Python 3.13.5**
- **Data**: Pandas, NumPy
- **ML**: scikit-learn, XGBoost
- **Visualization**: Matplotlib, Seaborn
- **Deployment**: Streamlit
- **Database**: MySQL

---

## 📈 Key Results

### Clustering Insights
- **Budget Segment** (Cluster 0): 132 phones, avg ₹9.8K, high discounts (29.4%)
- **Mid-Range** (Cluster 2): 166 phones, avg ₹17K, balanced offerings
- **Premium** (Cluster 1): 140 phones, avg ₹27K, moderate discounts
- **Luxury** (Cluster 3): 28 phones, avg ₹102K, lowest discounts (7.5%)

### Classification Performance
- **Best Model**: XGBoost (96.1% accuracy on test set)
- **Best F1-Macro**: 0.961
- **Prediction Classes**: Low, Medium, High price categories

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Notebook (Full Analysis)
```bash
jupyter notebook Mobiles.ipynb
```

### 3. Deploy with Streamlit
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in browser

### 4. Make Predictions
- **Single**: Enter brand, rating, storage, discount
- **Batch**: Upload CSV with multiple phones
- **Download**: Get predictions in CSV format

---

## 📊 Model Comparison Table

| Model | Accuracy | F1-Macro | Training Time |
|-------|----------|----------|---------------|
| LogisticRegression | 90.7% | 0.905 | Fast |
| SVC | 86.8% | 0.869 | Medium |
| KNN | 88.4% | 0.883 | Fast |
| RandomForest | 95.3% | 0.953 | Slow |
| **XGBoost** | **96.1%** | **0.961** | Medium |

---

## 📝 Notes
- Data is from Flipkart mobile listings (50 search pages)
- Price categories created using quantile-based binning (q=3)
- Features: Rating, Discount, Storage_GB, Top 8 Brands (one-hot encoded)
- Models handle missing values via fillna(0)
- Streamlit app requires `data/mobiles_cleaned.csv` to train models

---

**Created**: December 2025  
**Status**: ✅ Complete & Deployed
