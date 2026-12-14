import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import pickle
import scipy as sp

from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ====== 定数 ======
LABEL_NAMES = {0: "Stop", 1: "Distracted\nWalking", 2: "Not Distracted\nWalking"}
FEATURE_COLS = ["ax", "ay", "az", "wx", "wy", "wz"]
SAMPLING_RATE = 100

# ====== 特徴量抽出 ======
def extract_features_from_segment(segment: pd.DataFrame) -> dict:
    for c in FEATURE_COLS:
        if c not in segment.columns:
            raise ValueError(f"列が不足しています: {c}")

    feats = {}
    for col in FEATURE_COLS:
        s = segment[col]
        feats[f"{col}_mean"]   = s.mean()
        feats[f"{col}_std"]    = s.std()
        feats[f"{col}_min"]    = s.min()
        feats[f"{col}_max"]    = s.max()
        feats[f"{col}_median"] = s.median()
        feats[f"{col}_range"]  = s.max() - s.min()
        feats[f"{col}_q1"] = s.quantile(0.25)
        feats[f"{col}_q3"] = s.quantile(0.75)
        feats[f'{col}_skew'] = s.skew() #歪度
        feats[f'{col}_kurt'] = s.kurt() #尖度
        feats[f'{col}_iqr'] = sp.stats.iqr(s) #四分位範囲

    if "class" in segment.columns and not segment["class"].empty:
        feats["class"] = segment["class"].mode().iloc[0]

    return feats


def segment_and_extract(df: pd.DataFrame, window_size: int, stride: int) -> pd.DataFrame:
    rows, n = [], len(df)
    for start in range(0, max(n - window_size + 1, 0), stride):
        seg = df.iloc[start : start + window_size]
        rows.append(extract_features_from_segment(seg))

    if not rows:
        raise ValueError("ウィンドウが作れません。window/stride を見直してください。")

    return pd.DataFrame(rows)


# ====== 学習・評価 ======
def train_and_evaluate(feature_df: pd.DataFrame, tree: int, max_depth: int):
    if "class" not in feature_df.columns:
        raise ValueError("特徴量データに 'class' 列がありません。")

    X = feature_df.drop(columns=["class"])
    y = feature_df["class"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.8, stratify=y, random_state=42)

    rf = RandomForestClassifier(n_estimators=tree, max_depth=max_depth, random_state=42)
    rf.fit(Xtr, ytr)

    yhat = rf.predict(Xte)
    acc = metrics.accuracy_score(yte, yhat)

    classes_sorted = sorted(pd.unique(y))
    disp_labels = [LABEL_NAMES.get(c, str(c)) for c in classes_sorted]
    cm = confusion_matrix(yte, yhat, labels=classes_sorted)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    ConfusionMatrixDisplay(cm, display_labels=disp_labels).plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix - RandomForest")
    fig.tight_layout()

    return rf, acc, fig

def predict_segment(model, df_segment: pd.DataFrame):
    feats = extract_features_from_segment(df_segment)
    X = pd.DataFrame([feats]).drop(columns=[c for c in ["class"] if c in feats], errors="ignore")
    pred = model.predict(X)[0]
    return LABEL_NAMES.get(pred, str(pred))

# ====== Streamlit UI ======
st.set_page_config(page_title="train model", page_icon=":material/network_intelligence_update:")
st.title("モデル作成ページ")
if st.session_state["login"]:
    with st.sidebar:
        st.header("スライドパラメータ")
        st.write(f"ウィンドウサイズ : {st.session_state["window_size"]}")
        st.write(f"ストライド : {st.session_state["stride"]}")

        st.header("ランダムフォレストパラメータ")
        st.write(f"木の数(n_estimators) : {st.session_state["n_estimators"]}")
        st.write(f"最大深さ(max_depth) : {st.session_state["max_depth"]}")

    st.subheader("学習用Excel（train_data.xlsx）をアップロード")
    model_file = st.file_uploader("列: time, ax, ay, az, wx, wy, wz, class, detail（detailは任意）", type=["xlsx"])

    # -------- 実行ボタン --------
    if st.button("実行する", disabled=not(model_file)):
        try:
            with st.spinner("モデル作成中..."):
                train_df = pd.read_excel(model_file)
                train_df = train_df.drop(columns=[c for c in ["time", "detail"] if c in train_df.columns], errors="ignore")
                    
                feat_df = segment_and_extract(train_df, st.session_state["window_size"], st.session_state["stride"])
                st.success(f"特徴量: {feat_df.shape[0]} ウィンドウ / {feat_df.shape[1]} 列")

                rf, acc, fig_cm = train_and_evaluate(feat_df, st.session_state["n_estimators"], st.session_state["max_depth"])
                st.metric("RandomForest accuracy", f"{acc:.4f}")
                st.pyplot(fig_cm, clear_figure=True)
                    
                # ====== 学習モデル 保存（正常動作するよう修正済み）======
                st.download_button(
                    "学習モデルをpickle形式で保存",
                    data=pickle.dumps(rf),
                    file_name="model.pkl",
                )
        except Exception as e:
            st.error(f"エラー: {e}")
else:
    st.warning("この機能を使うにはホームでログインしてください", icon="🚨")