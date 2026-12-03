# -*- coding: utf-8 -*-
"""
肺炎患者院内死亡风险预测 · Streamlit 网页应用
================================================
模型：ANN（MLPClassifier），13 个特征，训练于 MIMIC 肺炎队列。
预处理管线已用 generate_assets.py 逐列校验（标准化、温莎化、分类变量保持原始编码）。
"""
import warnings
warnings.filterwarnings("ignore")

import io
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================================================================
# CONFIG
# ================================================================
MODEL_FILE = "ann_model.pkl"
ASSETS_FILE = "app_assets.pkl"
OUTCOME_LABEL = "院内死亡"
RISK_TITLE = "预测死亡概率"
APP_TITLE = "🫁 肺炎患者院内死亡风险预测"
APP_SUBTITLE = "基于 MIMIC 数据库 · ANN（人工神经网络）模型 · 13 项临床特征"

SHAP_IMG_WIDTH = 720

# 风险分层阈值
HIGH_THRESHOLD = 0.5
MID_THRESHOLD = 0.2

# ---- 连续变量：12 个。滑块范围来自训练集实测 min/max，默认值取中位数 ----
# 注意：min/max/step 类型统一为 float，避免 Streamlit 滑块类型错误
FEATURE_META = {
    "age": {"label": "年龄", "unit": "岁", "lo": 24.28, "hi": 93.41, "step": 0.1,
            "default": 68.45, "help": "患者年龄（MIMIC 中 >89 岁已脱敏处理）"},
    "hosp_los_days": {"label": "住院时长", "unit": "天", "lo": 1.49, "hi": 85.39, "step": 0.1,
            "default": 12.27, "help": "本次住院的总天数"},
    "heart_rate": {"label": "心率", "unit": "次/分", "lo": 52.0, "hi": 149.0, "step": 1.0,
            "default": 92.0, "help": "入 ICU 后首次心率记录"},
    "sofa": {"label": "SOFA 评分", "unit": "分", "lo": 0.0, "hi": 10.0, "step": 1.0,
            "default": 1.0, "help": "序贯器官衰竭评估评分，分值越高病情越重"},
    "spo2": {"label": "血氧饱和度", "unit": "%", "lo": 81.0, "hi": 100.0, "step": 1.0,
            "default": 97.0, "help": "脉搏血氧饱和度（SpO₂）"},
    "resp_rate": {"label": "呼吸频率", "unit": "次/分", "lo": 10.0, "hi": 40.0, "step": 1.0,
            "default": 21.0, "help": "入 ICU 后首次呼吸频率记录"},
    "bun": {"label": "尿素氮 (BUN)", "unit": "mg/dL", "lo": 5.0, "hi": 125.0, "step": 1.0,
            "default": 23.0, "help": "血液尿素氮，反映肾功能"},
    "platelet": {"label": "血小板计数", "unit": "×10⁹/L", "lo": 20.0, "hi": 628.73, "step": 0.01,
            "default": 202.91, "help": "血小板计数"},
    "temperature": {"label": "体温", "unit": "°C", "lo": 34.0, "hi": 39.33, "step": 0.01,
            "default": 36.83, "help": "入 ICU 后首次体温记录"},
    "hemoglobin": {"label": "血红蛋白", "unit": "g/dL", "lo": 5.93, "hi": 16.10, "step": 0.01,
            "default": 10.50, "help": "血红蛋白检测值"},
    "wbc": {"label": "白细胞计数 (WBC)", "unit": "×10⁹/L", "lo": 0.8, "hi": 43.0, "step": 0.01,
            "default": 11.50, "help": "白细胞计数，反映感染/炎症程度"},
    "sbp_ni": {"label": "收缩压 (SBP)", "unit": "mmHg", "lo": 73.0, "hi": 188.0, "step": 1.0,
            "default": 121.0, "help": "无创收缩压"},
}

# ---- 分类变量：1 个。训练时保持原始 0/1 编码，未标准化 ----
CATEGORICAL_META = {
    "malignant_cancer": {"label": "恶性肿瘤",
                  "options": {0: "否（无恶性肿瘤）", 1: "是（合并恶性肿瘤）"},
                  "default": 0, "help": "是否合并恶性肿瘤（Charlson 合并症）"},
}

# ================================================================
# 页面设置与缓存资源
# ================================================================
st.set_page_config(page_title=APP_TITLE, page_icon="🫁", layout="wide",
                   initial_sidebar_state="expanded")
APP_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_model():
    with open(os.path.join(APP_DIR, MODEL_FILE), "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_assets():
    with open(os.path.join(APP_DIR, ASSETS_FILE), "rb") as f:
        return pickle.load(f)


MODEL = load_model()
ASSETS = load_assets()

FEATURE_ORDER = ASSETS["feature_order"]
CONTINUOUS_VARS = ASSETS["continuous_vars"]
SCALER_PARAMS = ASSETS["scaler_params"]

# 超出训练范围的值温莎化钳制到训练边界
CLAMP_RANGE = {v: (SCALER_PARAMS[v]["min"], SCALER_PARAMS[v]["max"]) for v in CONTINUOUS_VARS}

LABELS = {**{k: m["label"] for k, m in FEATURE_META.items()},
          **{k: m["label"] for k, m in CATEGORICAL_META.items()}}


# ================================================================
# 预处理 —— 必须与训练管线一致
# ================================================================
def preprocess(raw: dict):
    """用户输入 -> 模型输入。

    连续变量：先钳制到训练范围（温莎化），再用训练集 mean/std 标准化；
    分类变量：保持原始编码（训练时未标准化，已实测验证）。
    """
    clamped, row = [], {}
    for v in FEATURE_ORDER:
        if v in CONTINUOUS_VARS:
            val = float(raw[v])
            lo, hi = CLAMP_RANGE[v]
            if val < lo:
                clamped.append(f"{LABELS[v]}：{val:g} → {lo:.2f}（低于训练范围，已钳制）")
                val = lo
            elif val > hi:
                clamped.append(f"{LABELS[v]}：{val:g} → {hi:.2f}（高于训练范围，已钳制）")
                val = hi
            row[v] = (val - SCALER_PARAMS[v]["mean"]) / SCALER_PARAMS[v]["std"]
        else:
            row[v] = float(raw[v])
    return pd.DataFrame([row], columns=FEATURE_ORDER), clamped


# ================================================================
# SHAP
# ================================================================
@st.cache_resource
def get_shap_explainer():
    import shap
    return shap.KernelExplainer(
        lambda X: MODEL.predict_proba(pd.DataFrame(X, columns=FEATURE_ORDER))[:, 1],
        ASSETS["shap_background"],
    )


def render_shap_waterfall(X_model_input: pd.DataFrame):
    """SHAP 瀑布图，固定像素宽度渲染。"""
    import shap
    explainer = get_shap_explainer()
    with st.spinner("正在计算 SHAP 解释（约数秒）…"):
        try:                                    # shap >= 0.45
            sv = explainer(X_model_input, silent=True)
        except TypeError:                       # 旧版 shap
            vals = explainer.shap_values(X_model_input, nsamples=300, silent=True)
            if isinstance(vals, list):
                vals = vals[-1] if len(vals) > 1 else vals[0]
            sv = shap.Explanation(values=vals, base_values=explainer.expected_value,
                                  data=X_model_input.iloc[0].values,
                                  feature_names=list(X_model_input.columns))

    fig = plt.figure(figsize=(8, 5.6), dpi=110)
    shap.plots.waterfall(sv[0], max_display=len(FEATURE_ORDER), show=False)
    plt.title("SHAP 瀑布图：各特征对本次预测的贡献", fontsize=12, fontweight="bold")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    st.image(buf, width=SHAP_IMG_WIDTH)
    return sv


# ================================================================
# 风险仪表盘
# ================================================================
def risk_gauge(prob: float):
    fig, ax = plt.subplots(figsize=(4.6, 2.9), dpi=120)
    left, theta, n_seg = np.pi * 0.75, np.pi * 1.5, 100
    thetas = np.linspace(left, left + theta, n_seg)
    for i, t in enumerate(thetas):
        frac = i / (n_seg - 1)
        color = "#2e9e5b" if frac < MID_THRESHOLD else ("#f2b134" if frac < HIGH_THRESHOLD else "#d64545")
        ax.plot([np.cos(t), np.cos(t + 0.016)], [np.sin(t), np.sin(t + 0.016)],
                lw=13, color=color, solid_capstyle="butt")
    angle = left + theta * min(max(prob, 0), 1)
    ax.annotate("", xy=(0.62 * np.cos(angle), 0.62 * np.sin(angle)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2.5))
    ax.text(0, -0.18, f"{prob * 100:.1f}%", ha="center", va="center", fontsize=30,
            fontweight="bold",
            color="#d64545" if prob >= HIGH_THRESHOLD else ("#f2b134" if prob >= MID_THRESHOLD else "#2e9e5b"))
    ax.text(0, -0.45, RISK_TITLE, ha="center", va="center", fontsize=11, color="#555555")
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-0.55, 1.1); ax.axis("off")
    return fig


# ================================================================
# 主页面
# ================================================================
def page_prediction():
    st.markdown(
        f"""
        <div style='background:linear-gradient(90deg,#1f4e79,#2d6da3);padding:22px 28px;
                    border-radius:14px;color:white;'>
            <h1 style='margin:0;font-size:26px;'>{APP_TITLE}</h1>
            <p style='margin:8px 0 0;font-size:14px;opacity:0.92;'>{APP_SUBTITLE}</p>
        </div>
        """, unsafe_allow_html=True)

    # 模型性能摘要
    info = ASSETS.get("train_info", {})
    roc = ASSETS.get("roc_test") or {}
    perf_bits = []
    if info.get("auc_train") is not None:
        perf_bits.append(f"训练集 AUC = {info['auc_train']:.3f}")
    if roc.get("auc") is not None:
        perf_bits.append(f"测试集 AUC = {roc['auc']:.3f}")
    if info.get("acc_test") is not None:
        perf_bits.append(f"测试集准确率 = {info['acc_test']:.3f}")
    if info.get("event_rate_train") is not None:
        perf_bits.append(f"训练事件率 = {info['event_rate_train']*100:.1f}%")
    if perf_bits:
        st.caption("模型性能：" + "　|　".join(perf_bits))
    st.markdown("")

    with st.sidebar:
        st.markdown("### 📋 患者特征输入")
        raw = {}
        st.markdown("#### 🔬 连续变量（12 项）")
        for v, m in FEATURE_META.items():
            raw[v] = st.slider(f"{m['label']} ({m['unit']})", m["lo"], m["hi"], m["default"],
                               step=m["step"], help=m["help"])
        st.markdown("#### 🏷️ 分类变量（1 项）")
        for v, m in CATEGORICAL_META.items():
            options = list(m["options"].keys())
            labels = [m["options"][k] for k in options]
            sel = st.selectbox(m["label"], labels, index=options.index(m["default"]), help=m["help"])
            raw[v] = options[labels.index(sel)]
        st.divider()
        predict_clicked = st.button("🔮 开始预测", type="primary", width="stretch")

    col_info, col_result = st.columns([1.15, 1])

    with col_info:
        st.markdown("#### 📥 已输入的特征")
        rows = []
        for v in FEATURE_ORDER:
            if v in CATEGORICAL_META:
                val = CATEGORICAL_META[v]["options"][raw[v]]
            else:
                val = f"{raw[v]:g} {FEATURE_META[v]['unit']}"
            rows.append({"特征": LABELS[v], "输入值": val})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.info("💡 连续变量会先温莎化钳制到训练范围，再用训练集均值±标准差标准化；"
                "分类变量保持原始编码（与训练管线一致）。", icon="ℹ️")

    if not predict_clicked:
        with col_result:
            st.markdown("#### 📤 预测结果")
            st.warning("请在左侧调整患者特征，然后点击 **🔮 开始预测**。")
        return

    X_model, clamped = preprocess(raw)
    prob = float(MODEL.predict_proba(X_model)[0][1])

    with col_result:
        st.markdown("#### 📤 预测结果")
        c1, c2 = st.columns([1, 1.1])
        with c1:
            st.pyplot(risk_gauge(prob), clear_figure=True)
        with c2:
            st.metric(f"{OUTCOME_LABEL}概率", f"{prob * 100:.1f}%",
                      delta=f"分层：{'高风险 ⚠️' if prob >= HIGH_THRESHOLD else '非高风险'} "
                            f"(阈值 {HIGH_THRESHOLD})", delta_color="inverse")
            st.progress(min(prob, 1.0))
            st.caption(f"{OUTCOME_LABEL}概率：{prob * 100:.1f}%")

        if prob >= HIGH_THRESHOLD:
            st.error("🔴 **预测为高风险**。建议加强监护、重新评估器官功能、积极干预并尽早沟通预后。", icon="🚨")
        elif prob >= MID_THRESHOLD:
            st.warning("🟡 **预测为中等风险**。建议密切监测、复查治疗方案，警惕病情恶化。", icon="⚠️")
        else:
            st.success("🟢 **预测为低风险**。维持常规管理并定期复评。", icon="✅")

        if clamped:
            with st.expander("⚠️ 部分输入超出训练范围，已温莎化钳制"):
                for c in clamped:
                    st.write(f"- {c}")

    st.divider()
    st.markdown("#### 🔍 模型可解释性（SHAP 分析）")
    st.markdown("红色条**升高**预测风险，蓝色条**降低**风险；条越长表示贡献越大。")
    try:
        sv = render_shap_waterfall(X_model)
        vals = sv.values[0]
        order = np.argsort(-np.abs(vals))
        up = [FEATURE_ORDER[i] for i in order if vals[i] > 0][:3]
        down = [FEATURE_ORDER[i] for i in order if vals[i] < 0][:3]
        parts = []
        if up:
            parts.append("**主要升高风险的因素**：" + "、".join(LABELS[v] for v in up))
        if down:
            parts.append("**主要降低风险的因素**：" + "、".join(LABELS[v] for v in down))
        if parts:
            st.markdown("　".join(parts))
    except Exception as e:  # noqa: BLE001
        st.warning(f"SHAP 解释生成失败（{e}）；上述预测结果不受影响。")

    st.caption("⚠️ 免责声明：本工具仅用于科研与教学，模型基于回顾性数据训练，"
               "预测结果不能替代临床医生的判断。")


def main():
    page_prediction()
    st.divider()
    st.caption("仅供科研与教学使用 · ANN 模型 · MIMIC 肺炎队列")


if __name__ == "__main__":
    main()
