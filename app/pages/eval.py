import streamlit as st
import pandas as pd
import numpy as np
import pickle
import scipy as sp

from sklearn.metrics import accuracy_score, classification_report

# ====== 定数 ======
LABEL_NAMES = {0: "Stop", 1: "Distracted Walking", 2: "Not Distracted Walking"}
FEATURE_COLS = ["ax", "ay", "az", "wx", "wy", "wz"]

st.set_page_config(page_title="モデル評価（条件別）", page_icon=":material/analytics:")


# ====== 特徴量抽出（eval用に detail も持たせる） ======
def extract_features_from_segment(segment: pd.DataFrame) -> dict:
    for c in FEATURE_COLS:
        if c not in segment.columns:
            raise ValueError(f"列が不足しています: {c}")

    feats = {}
    for col in FEATURE_COLS:
        s = segment[col]
        feats[f"{col}_mean"] = s.mean()
        feats[f"{col}_std"] = s.std()
        feats[f"{col}_min"] = s.min()
        feats[f"{col}_max"] = s.max()
        feats[f"{col}_median"] = s.median()
        feats[f"{col}_range"] = s.max() - s.min()
        feats[f"{col}_q1"] = s.quantile(0.25)
        feats[f"{col}_q3"] = s.quantile(0.75)
        feats[f'{col}_skew'] = s.skew() #歪度
        feats[f'{col}_kurt'] = s.kurt() #尖度
        feats[f'{col}_iqr'] = sp.stats.iqr(s) #四分位範囲

    # 正解ラベル（class）と条件（detail）は多数決で代表値を取る
    if "class" in segment.columns and not segment["class"].empty:
        feats["class"] = segment["class"].mode().iloc[0]
    if "detail" in segment.columns and not segment["detail"].empty:
        feats["detail"] = segment["detail"].mode().iloc[0]

    return feats


def segment_and_extract(
    df: pd.DataFrame, window_size: int, stride: int
) -> pd.DataFrame:
    rows, n = [], len(df)
    for start in range(0, max(n - window_size + 1, 0), stride):
        seg = df.iloc[start : start + window_size]
        rows.append(extract_features_from_segment(seg))

    if not rows:
        raise ValueError("ウィンドウが作れません。window/stride を見直してください。")

    return pd.DataFrame(rows)


# ====== Streamlit UI ======
st.title("モデル評価ページ（条件別）")
if st.session_state["login"]:
    st.write(
        "ラベル付きデータ（test_data.xlsx 等）を使って、学習済みモデルの精度を条件ごとに評価します。"
    )

    with st.sidebar:
        st.header("スライドパラメータ")
        window = st.session_state["window_size"]
        stride = st.session_state["stride"]
        st.write(f"ウィンドウサイズ : {window}")
        st.write(f"ストライド : {stride}")

    st.subheader("① ラベル付きデータ（test_data.xlsx）をアップロード")
    data_file = st.file_uploader(
        "列: time, ax, ay, az, wx, wy, wz, class, detail", type=["xlsx"]
    )

    st.subheader("② 学習済みモデル（model.pkl）をアップロード")
    model_file = st.file_uploader(
        "train_modelページで保存した pickle ファイル", type=["pkl"]
    )

    if st.button("評価する", disabled=not (data_file or model_file)):
        if not data_file or not model_file:
            st.error("データファイルとモデルファイルの両方をアップロードしてください。")
        else:
            try:
                with st.spinner("評価中..."):
                    df = pd.read_excel(data_file)
                    model = pickle.load(model_file)

                    feat_df = segment_and_extract(df, window, stride)

                    if "class" not in feat_df.columns:
                        st.error(
                            "特徴量に 'class' 列がありません。元データに class 列が含まれているか確認してください。"
                        )
                    else:
                        # ===== 全体の精度 =====
                        X = feat_df.drop(columns=["class", "detail"], errors="ignore")
                        y_true = feat_df["class"].to_numpy()
                        y_pred = model.predict(X)

                        acc = accuracy_score(y_true, y_pred)
                        st.metric("全体の精度 (accuracy)", f"{acc:.4f}")

                        # ===== クラスごとの指標 =====
                        st.subheader("クラスごとの指標")
                        report = classification_report(
                            y_true,
                            y_pred,
                            target_names=[
                                LABEL_NAMES.get(i, str(i))
                                for i in sorted(np.unique(y_true))
                            ],
                            output_dict=True,
                            zero_division=0,
                        )
                        rep_df = (
                            pd.DataFrame(report)
                            .T.reset_index()
                            .rename(columns={"index": "class"})
                        )
                        st.dataframe(rep_df, use_container_width=True)

                        # ===== detail（条件）ごとの精度 =====
                        if "detail" in feat_df.columns:
                            st.subheader("条件（detail）ごとの精度")

                            feat_df["y_true"] = y_true
                            feat_df["y_pred"] = y_pred

                            rows = []
                            for detail, g in feat_df.groupby("detail"):
                                acc_d = accuracy_score(g["y_true"], g["y_pred"])
                                rows.append(
                                    {
                                        "detail": detail,
                                        "n_windows": len(g),
                                        "accuracy": acc_d,
                                    }
                                )

                            det_df = pd.DataFrame(rows).sort_values(
                                "accuracy", ascending=False
                            )
                            st.dataframe(det_df, use_container_width=True)

                            st.info(
                                "detail 列は test_data.xlsx の『歩きスマホ(縦向き)』などの条件名をそのまま使っています。"
                            )

                            # CSVダウンロード
                            csv = det_df.to_csv(index=False).encode("utf-8-sig")
                            st.download_button(
                                "条件ごとの精度表をCSVでダウンロード",
                                data=csv,
                                file_name="detail_accuracy.csv",
                                mime="text/csv",
                            )

            except Exception as e:
                st.error(f"エラーが発生しました: {e}")
else:
    st.warning("この機能を使うにはホームでログインしてください", icon="🚨")