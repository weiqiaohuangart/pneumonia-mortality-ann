# 肺炎患者院内死亡风险预测 · Streamlit 网页应用

基于 MIMIC 数据库肺炎队列训练的 **ANN（人工神经网络）** 模型，提供交互式风险预测网页。

## 一、文件清单

| 文件 | 说明 |
|---|---|
| `app.py` | Streamlit 应用主程序（中文界面） |
| `ann_model.pkl` | 训练好的 ANN 模型（sklearn MLPClassifier，13 特征） |
| `app_assets.pkl` | 应用资产：特征顺序、标准化参数、SHAP 合成背景、ROC 与性能 |
| `requirements.txt` | 依赖清单（sklearn 版本与训练环境严格一致） |
| `README.md` | 本说明文档 |

## 二、模型信息

- **模型**：MLPClassifier，隐藏层 (25,)，relu 激活，adam 求解器，random_state=123
- **结局**：院内死亡（`hosp_expire_flag`）
- **特征（13 项，严格顺序）**：age、malignant_cancer、hosp_los_days、heart_rate、sofa、spo2、resp_rate、bun、platelet、temperature、hemoglobin、wbc、sbp_ni
- **预处理**：12 个连续变量先温莎化钳制到训练范围，再用**训练集**均值±标准差标准化；`malignant_cancer` 为 0/1 分类变量，保持原始编码（未标准化）
- **性能**：训练集 AUC ≈ 0.777，测试集 AUC ≈ 0.680（n=2829），测试集准确率 ≈ 0.783
- **训练样本**：6599 例（事件率 22.8%）；测试样本 2829 例

> 预处理管线已用 `generate_assets.py` 逐列校验：连续变量复算标准化与 `train_data_scaled.csv` 最大误差 < 3.5×10⁻⁴，分类变量零误差。

## 三、本地运行

```bash
# 1. 进入本目录
cd "D:\MIMIC数据库代码课件\MIMIC魔方第三期AI科研实战课程-2026.11.2-解压密码在群公告\02-课程代码\05-python机器学习课程肺炎院内死亡\网页端部署"

# 2. 安装依赖（sklearn 版本必须与训练环境一致）
pip install -r requirements.txt

# 3. 启动应用
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。

Windows 若在沙箱/受限环境运行，需先设置 matplotlib 缓存目录：

```bash
set MPLCONFIGDIR=C:\RTEMP
streamlit run app.py
```

## 四、部署到 Streamlit Cloud（公网分享）

### 第 1 步：上传到 GitHub
1. 在 GitHub 新建一个公开仓库（如 `pneumonia-mortality-ann`）。
2. 将本目录的 5 个交付文件（`app.py`、`ann_model.pkl`、`app_assets.pkl`、`requirements.txt`、`README.md`）上传到仓库根目录。
   - 最简单的方式：网页端拖拽上传。
   - 或用命令行：
     ```bash
     git init
     git add app.py ann_model.pkl app_assets.pkl requirements.txt README.md
     git commit -m "Initial commit"
     git remote add origin https://github.com/<你的用户名>/pneumonia-mortality-ann.git
     git push -u origin main
     ```

### 第 2 步：在 Streamlit Cloud 部署
1. 打开 https://share.streamlit.io ，用 GitHub 账号登录。
2. 点击 **New app**，填写：
   - Repository：`<你的用户名>/pneumonia-mortality-ann`
   - Branch：`main`
   - Main file path：`app.py`
3. 点击 **Deploy**，等待构建完成（首次约 2–5 分钟）。

### 第 3 步：验证与分享
- 部署成功后会得到形如 `https://<子域名>.streamlit.app` 的公网链接。
- 打开链接，确认页面渲染正常、点击预测能得到概率与 SHAP 图。
- 将该链接分享给他人即可。

## 五、注意事项

1. **隐私安全**：SHAP 背景数据使用 k-means 合成的 25 个质心，不含任何真实患者记录，可安全公开部署。
2. **版本一致**：`ann_model.pkl` 由 sklearn 1.7.1 训练，请务必保持 `requirements.txt` 中的版本一致，否则反序列化可能失败。
3. **用途限制**：本工具仅用于科研与教学，预测结果不能替代临床判断。
4. **资产更新**：若修改 `app_assets.pkl`，需重启 Streamlit 服务（`@st.cache_resource` 不会因 pkl 内容变化自动失效）。
