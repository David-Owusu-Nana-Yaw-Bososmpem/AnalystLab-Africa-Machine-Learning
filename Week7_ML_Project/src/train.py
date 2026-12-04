import argparse, json, re
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"2021_rws.csv"
ART=ROOT/"artifacts"; ART.mkdir(exist_ok=True)
TARGET_MATCH="Imagine that COVID-19 is cured or eradicated."
TARGET_SUFFIX="prefer to work remotely?"
def parse_percent(value):
    if pd.isna(value): return np.nan
    s=str(value).strip().lower()
    if "prefer not" in s: return 0.0
    if "less than 10" in s: return 5.0
    if "half" in s: return 50.0
    m=re.search(r"(\d+(?:\.\d+)?)\s*%",s)
    return float(m.group(1)) if m else np.nan
def target_class(value):
    if pd.isna(value): return np.nan
    if value==0: return "No remote preference"
    if value<=40: return "Some remote preference"
    return "Majority remote preference"
def main():
    df=pd.read_csv(DATA)
    target_cols=[c for c in df.columns if TARGET_MATCH in c and TARGET_SUFFIX in c]
    if len(target_cols)!=1: raise ValueError(f"Could not uniquely identify target column: {target_cols}")
    target_col=target_cols[0]
    pct=df[target_col].map(parse_percent)
    y=pct.map(target_class)
    valid=y.notna()
    df=df.loc[valid].copy(); y=y.loc[valid]
    # Candidate features: respondent/job profile, current work arrangements, employer policy/support,
    # time allocation, barriers, wellbeing and self-reported productivity.
    # Explicitly exclude Response ID, all preference questions, and the future target.
    cols=list(df.columns[1:10])+[df.columns[11]]+list(df.columns[14:17])+list(df.columns[18:34])+list(df.columns[37:47])+list(df.columns[49:65])+list(df.columns[93:96])+[df.columns[107]]
    features=[c for c in cols if "prefer" not in c.lower() and "response id" not in c.lower()]
    X=df[features].copy()
    birth= df.columns[1]
    X[birth]=pd.to_numeric(X[birth],errors="coerce")
    numeric=[birth]; categorical=[c for c in features if c not in numeric]
    prep=ColumnTransformer([
      ("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
      ("categorical",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=3))]),categorical)
    ])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
    candidates={
      "majority_baseline":DummyClassifier(strategy="most_frequent"),
      "logistic_regression":Pipeline([("preprocess",prep),("model",LogisticRegression(max_iter=2000,class_weight="balanced"))]),
      "random_forest":Pipeline([("preprocess",prep),("model",RandomForestClassifier(n_estimators=400,min_samples_leaf=3,class_weight="balanced_subsample",random_state=42,n_jobs=-1))])
    }
    metrics={}; fitted={}
    for name,model in candidates.items():
        model.fit(Xtr,ytr); fitted[name]=model
        pred=model.predict(Xte)
        p,r,f,_=precision_recall_fscore_support(yte,pred,average="macro",zero_division=0)
        metrics[name]={"accuracy":float(accuracy_score(yte,pred)),"precision_macro":float(p),"recall_macro":float(r),"f1_macro":float(f),
          "classification_report":classification_report(yte,pred,output_dict=True,zero_division=0),
          "confusion_matrix":confusion_matrix(yte,pred,labels=["No remote preference","Some remote preference","Majority remote preference"]).tolist()}
    best=fitted["random_forest"]
    joblib.dump({"model":best,"feature_columns":features,"target_column":target_col,
      "class_labels":["No remote preference","Some remote preference","Majority remote preference"]},ART/"remote_preference_model.joblib")
    (ART/"evaluation_details.json").write_text(json.dumps(metrics,indent=2))
    pd.DataFrame(metrics).T.drop(columns=["classification_report","confusion_matrix"]).to_csv(ART/"model_comparison.csv")
    print(json.dumps({k:{m:v for m,v in val.items() if m not in ("classification_report","confusion_matrix")} for k,val in metrics.items()},indent=2))
if __name__=="__main__": main()
