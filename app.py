import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier

# ==================== Configuration ====================
DATA_PATH = 'data/mobiles_cleaned.csv'
MODELS_DIR = 'models'
MODEL_CHECKPOINT = os.path.join(MODELS_DIR, 'supervised_model_checkpoint.pkl')

# ==================== Page Config ====================
st.set_page_config(
    page_title='Mobile Price Predictor - Supervised Learning',
    layout='wide',
    initial_sidebar_state='expanded'
)

st.title('📱 Mobile Price Category Predictor')
st.markdown('**Supervised Learning Model Deployment** | Predict: Low / Medium / High')

# ==================== Utility Functions ====================

def prepare_features(df, top_brands=None, le=None):
    """Prepare features matching training pipeline"""
    df = df.copy()
    
    # Extract Storage GB
    if 'Storage' in df.columns:
        df['Storage_GB'] = df['Storage'].astype(str).str.extract(r'(\d+)').astype(float)
    else:
        df['Storage_GB'] = np.nan
    
    # Ensure numeric
    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce').fillna(4.0)
    df['Discount'] = pd.to_numeric(df['Discount'], errors='coerce').fillna(0)
    
    # Brand encoding
    if top_brands is None:
        top_brands = df['Brand'].value_counts().head(8).index.tolist() if 'Brand' in df.columns else []
    
    df['Brand_mod'] = df['Brand'].apply(lambda x: x if x in top_brands else 'Other') if 'Brand' in df.columns else 'Other'
    
    # Select features
    features = ['Rating', 'Discount', 'Storage_GB']
    X = df[features].copy()
    
    # One-hot encode brand
    X = pd.get_dummies(X, columns=[], prefix='')
    brand_dummies = pd.get_dummies(df['Brand_mod'], prefix='Brand', drop_first=True)
    X = pd.concat([X, brand_dummies], axis=1)
    X = X.fillna(0)
    
    return X, top_brands


@st.cache_data
def load_data():
    """Load cleaned dataset"""
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


def train_supervised_models(df):
    """Train all 5 supervised models"""
    df_clean = df.dropna(subset=['Price']).copy()
    
    # Extract Storage GB
    df_clean['Storage_GB'] = df_clean['Storage'].astype(str).str.extract(r'(\d+)').astype(float)
    
    # Create price categories
    df_clean['price_cat'] = pd.qcut(df_clean['Price'], q=3, labels=['low', 'medium', 'high'])
    
    # Prepare features
    features = ['Rating', 'Discount', 'Storage_GB']
    top_brands = df_clean['Brand'].value_counts().head(8).index.tolist()
    df_clean['Brand_mod'] = df_clean['Brand'].apply(lambda x: x if x in top_brands else 'Other')
    
    X = df_clean[features + ['Brand_mod']].copy()
    X = pd.get_dummies(X, columns=['Brand_mod'], drop_first=True)
    X = X.fillna(0)
    
    y = df_clean['price_cat']
    
    # Encode labels to numeric
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Define models
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'SVC': SVC(probability=True),
        'KNN': KNeighborsClassifier(),
        'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, verbose=0)
    }
    
    trained_models = {}
    results = {}
    
    for name, model in models.items():
        # Create pipeline
        pipe = Pipeline([('scaler', StandardScaler()), ('clf', model)])
        pipe.fit(X_train, y_train)
        
        # Evaluate
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average='macro')
        
        trained_models[name] = pipe
        results[name] = {'accuracy': acc, 'f1_macro': f1}
    
    # Save checkpoint
    os.makedirs(MODELS_DIR, exist_ok=True)
    checkpoint = {
        'models': trained_models,
        'results': results,
        'top_brands': top_brands,
        'feature_columns': X.columns.tolist(),
        'label_encoder': le,
        'X_test': X_test,
        'y_test': y_test
    }
    joblib.dump(checkpoint, MODEL_CHECKPOINT)
    
    return trained_models, results, top_brands, X.columns.tolist(), le, X_test, y_test


def load_trained_models():
    """Load trained models from checkpoint"""
    if os.path.exists(MODEL_CHECKPOINT):
        try:
            checkpoint = joblib.load(MODEL_CHECKPOINT)
            return checkpoint
        except Exception as e:
            st.error(f"Failed to load models: {e}")
            return None
    return None


# ==================== Main App ====================

# Load data
cleaned = load_data()

# Sidebar
with st.sidebar:
    st.header('⚙️ Model Training')
    
    if cleaned is not None:
        if st.button('🔄 Train All 5 Supervised Models'):
            with st.spinner('Training 5 models (LogReg, SVC, KNN, RandomForest, XGBoost)...'):
                try:
                    models, results, top_brands, feature_cols, le, X_test, y_test = train_supervised_models(cleaned)
                    st.success('✅ All 5 models trained and saved!')
                    st.json(results)
                except Exception as e:
                    st.error(f'Training failed: {e}')
    
    st.markdown('---')
    st.markdown('**Data Path:** `data/mobiles_cleaned.csv`')
    st.markdown('**Models Path:** `models/supervised_model_checkpoint.pkl`')

# Load checkpoint
checkpoint = load_trained_models()

if checkpoint is None:
    st.warning('⚠️ No trained models found. Click "Train All 5 Supervised Models" in the sidebar to get started.')
    st.stop()

models = checkpoint['models']
results = checkpoint['results']
top_brands = checkpoint['top_brands']
feature_cols = checkpoint['feature_columns']
le = checkpoint['label_encoder']
X_test = checkpoint['X_test']
y_test = checkpoint['y_test']

# Create reverse label mapping
label_mapping = {i: label for i, label in enumerate(le.classes_)}

# ==================== Tab 1: Model Performance ====================
tab1, tab2, tab3 = st.tabs(['📊 Model Comparison', '🔮 Single Prediction', '📈 Batch Prediction'])

with tab1:
    st.header('Model Performance Comparison')
    
    # Display results table
    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values('accuracy', ascending=False)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric('Best Model', results_df.index[0], f"{results_df['accuracy'].iloc[0]:.1%}")
    with col2:
        st.metric('Best Accuracy', f"{results_df['accuracy'].max():.1%}", f"+{(results_df['accuracy'].max() - results_df['accuracy'].min()):.1%}")
    
    st.dataframe(results_df.style.highlight_max(axis=0), use_container_width=True)
    
    # Model evaluation on test set
    st.subheader('Test Set Predictions')
    
    col1, col2 = st.columns(2)
    with col1:
        selected_model = st.selectbox('Select model to evaluate:', list(models.keys()))
    
    if selected_model:
        model = models[selected_model]
        y_pred = model.predict(X_test)
        
        # Decode predictions
        y_test_decoded = [label_mapping[i] for i in y_test]
        y_pred_decoded = [label_mapping[i] for i in y_pred]
        
        acc = accuracy_score(y_test_decoded, y_pred_decoded)
        f1 = f1_score(y_test_decoded, y_pred_decoded, average='macro')
        
        col2.metric('Test Accuracy', f'{acc:.1%}')
        
        st.subheader(f'{selected_model} - Classification Report')
        report_text = classification_report(y_test_decoded, y_pred_decoded)
        st.code(report_text, language='text')

# ==================== Tab 2: Single Prediction ====================
with tab2:
    st.header('🔮 Make a Single Prediction')
    
    col1, col2 = st.columns(2)
    
    with col1:
        brand = st.text_input('Brand', value='Samsung', placeholder='e.g., Samsung, Redmi, POCO')
        rating = st.slider('Rating (★)', 0.0, 5.0, 4.0, 0.1)
    
    with col2:
        storage = st.selectbox('Storage', ['64 GB', '128 GB', '256 GB', '512 GB', 'Other'])
        discount = st.slider('Discount (%)', 0, 100, 10, 1)
    
    # Select model for prediction
    pred_model = st.selectbox('Choose model for prediction:', list(models.keys()), key='pred_model')
    
    if st.button('🎯 Predict', key='predict_single'):
        try:
            # Create input
            input_df = pd.DataFrame([{
                'Brand': brand,
                'Rating': rating,
                'Discount': discount,
                'Storage': storage
            }])
            
            # Prepare features
            X_pred, _ = prepare_features(input_df, top_brands=top_brands)
            
            # Align columns
            for col in feature_cols:
                if col not in X_pred.columns:
                    X_pred[col] = 0
            X_pred = X_pred[feature_cols]
            
            # Predict
            model = models[pred_model]
            pred_class = model.predict(X_pred)[0]
            pred_proba = model.predict_proba(X_pred)[0]
            
            # Decode
            pred_label = label_mapping[pred_class]
            
            # Display result
            st.success(f'### Predicted Category: **{pred_label.upper()}**')
            
            # Show probabilities
            st.subheader('Confidence Scores:')
            prob_df = pd.DataFrame({
                'Category': [label_mapping[i] for i in range(len(pred_proba))],
                'Probability': pred_proba
            }).sort_values('Probability', ascending=False)
            
            st.bar_chart(prob_df.set_index('Category'))
            
        except Exception as e:
            st.error(f'Prediction failed: {e}')

# ==================== Tab 3: Batch Prediction ====================
with tab3:
    st.header('📈 Batch Prediction (CSV Upload)')
    
    # Model selection
    batch_model = st.selectbox('Choose model for batch prediction:', list(models.keys()), key='batch_model')
    
    uploaded_file = st.file_uploader(
        'Upload CSV file with columns: Brand, Rating, Storage, Discount',
        type=['csv']
    )
    
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        st.write(f'**Uploaded {len(df_upload)} records**')
        st.dataframe(df_upload.head(), use_container_width=True)
        
        if st.button('🚀 Run Batch Prediction'):
            try:
                # Prepare features
                X_batch, _ = prepare_features(df_upload, top_brands=top_brands)
                
                # Align columns
                for col in feature_cols:
                    if col not in X_batch.columns:
                        X_batch[col] = 0
                X_batch = X_batch[feature_cols]
                
                # Predict
                model = models[batch_model]
                preds_encoded = model.predict(X_batch)
                preds = [label_mapping[i] for i in preds_encoded]
                
                # Add predictions to dataframe
                df_upload['predicted_category'] = preds
                
                # Show results
                st.subheader('Predictions')
                st.dataframe(df_upload, use_container_width=True)
                
                # Download button
                csv = df_upload.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label='📥 Download Predictions CSV',
                    data=csv,
                    file_name='predictions.csv',
                    mime='text/csv'
                )
                
                # Show summary statistics
                st.subheader('Prediction Summary')
                summary = df_upload['predicted_category'].value_counts()
                st.bar_chart(summary)
                
            except Exception as e:
                st.error(f'Batch prediction failed: {e}')

# ==================== Footer ====================
st.markdown('---')
st.markdown('''
**About:** This app deploys supervised learning models trained on Flipkart mobile phone data.
- **Models:** LogisticRegression, SVC, KNN, RandomForest, XGBoost
- **Target:** Price categories (Low/Medium/High)
- **Features:** Rating, Discount, Storage, Brand
''')
