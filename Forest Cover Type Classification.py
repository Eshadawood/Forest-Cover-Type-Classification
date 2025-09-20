#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ================================
# Forest Cover Type Classification
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

get_ipython().run_line_magic('matplotlib', 'inline')


# In[2]:


# Load Dataset (UCI Covertype)
df = pd.read_csv(r"C:\Users\eshad\Downloads\covertype.csv")  # change filename if needed

print("Dataset shape:", df.shape)
df.head()


# In[3]:


# Features and Target
X = df.drop("Cover_Type", axis=1)   # Features
y = df["Cover_Type"]                # Target

# Shift y for XGBoost (0-indexed)
y_xgb = y - 1

# Train-Test Split
X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_xgb, X_test_xgb, y_train_xgb, y_test_xgb = train_test_split(
    X, y_xgb, test_size=0.2, random_state=42, stratify=y_xgb
)


# In[4]:


# =====================
# Random Forest Classifier
# =====================
rf = RandomForestClassifier(random_state=42, n_jobs=-1)
rf.fit(X_train_rf, y_train_rf)

y_pred_rf = rf.predict(X_test_rf)

print("\n--- Random Forest Results ---")
print("Accuracy:", accuracy_score(y_test_rf, y_pred_rf))
print(classification_report(y_test_rf, y_pred_rf))

# Confusion Matrix
plt.figure(figsize=(10,6))
sns.heatmap(confusion_matrix(y_test_rf, y_pred_rf), annot=False, cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Feature Importance
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)[:20]
feat_imp.plot(kind="bar", figsize=(10,5))
plt.title("Top 20 Feature Importances (Random Forest)")
plt.show()


# In[5]:


# =====================
# XGBoost Classifier
# =====================
xgb_clf = xgb.XGBClassifier(
    objective="multi:softmax",
    num_class=len(y_xgb.unique()),
    eval_metric="mlogloss",
    random_state=42,
    use_label_encoder=False,
    n_jobs=-1
)
xgb_clf.fit(X_train_xgb, y_train_xgb)
y_pred_xgb = xgb_clf.predict(X_test_xgb)

# Convert XGBoost predictions back to original labels (1-7)
y_pred_xgb_orig = y_pred_xgb + 1

print("\n--- XGBoost Results ---")
print("Accuracy:", accuracy_score(y_test_rf, y_pred_xgb_orig))
print(classification_report(y_test_rf, y_pred_xgb_orig))

# Confusion Matrix
plt.figure(figsize=(10,6))
sns.heatmap(confusion_matrix(y_test_rf, y_pred_xgb_orig), annot=False, cmap="Greens")
plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# In[ ]:




