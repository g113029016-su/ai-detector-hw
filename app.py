import streamlit as st
import numpy as np
import pandas as pd
import re
import collections
import math

# --- 核心理論函數庫 (基於 HTML Slide 理論) ---

def calculate_burstiness(text):
    """
    計算句子節奏 (Burstiness) - 參考 Slide 9 & 10
    理論：AI 句長穩定，B 值低；人類長短句交錯，B 值高。
    """
    sentences = re.split(r'[。！？」？\n]', text)
    lengths = [len(s.strip()) for s in sentences if len(s.strip()) > 0]
    if len(lengths) < 2:
        return 0
    std_len = np.std(lengths)
    avg_len = np.mean(lengths)
    return std_len / (avg_len + 1e-6)

def calculate_perplexity_proxy(text):
    """
    簡化版困惑度 (Perplexity Proxy) - 參考 Slide 6 & 7
    理論：AI 文本通常位於高機率區，預測難度（熵）較低。
    """
    tokens = list(text)
    if not tokens: return 0
    counts = collections.Counter(tokens)
    # 計算字頻分布的熵
    entropy = -sum((count/len(tokens)) * math.log2(count/len(tokens)) for count in counts.values())
    return math.pow(2, entropy)

def calculate_stylometry(text):
    """
    寫作風格統計 (Stylometry) - 參考 Slide 13 & 15
    理論：分析詞彙多樣性 (TTR) 與人類特有的標點雜訊。
    """
    words = list(text)
    total_len = len(words) + 1e-6
    # TTR: Type-Token Ratio
    ttr = len(set(words)) / total_len
    # 標點符號比例
    punc_count = len(re.findall(r'[，。！？、…（）「」]', text))
    punc_ratio = punc_count / total_len
    return ttr, punc_ratio

# --- 偵測模型引擎 (混合特徵法) ---

def detect_ai(text):
    """
    綜合判斷邏輯 - 參考 Slide 29 完整架構
    """
    burstiness = calculate_burstiness(text)
    pp_proxy = calculate_perplexity_proxy(text)
    ttr, punc_ratio = calculate_stylometry(text)
    
    # 模版詞偵測 (XAI 偵測重點 - Slide 21)
    ai_patterns = ['首先', '其次', '總結來說', '此外', '值得注意的是', '然而', '綜上所述', '由於']
    pattern_count = sum(1 for p in ai_patterns if p in text)
    
    # 初始機率計算 (權重根據測試靈敏度調整)
    # 我們希望 AI 文本 (低 B, 低 PP) 得到高分
    ai_score = 20  # 基礎分
    
    # 1. 句長變異度權重 (Slide 9)
    if burstiness < 0.2: 
        ai_score += 35
    elif burstiness < 0.4:
        ai_score += 15
        
    # 2. 預測難度權重 (Slide 6)
    if pp_proxy < 18:
        ai_score += 25
        
    # 3. 模版詞權重 (Slide 21)
    if pattern_count >= 2:
        ai_score += 20
        
    # 4. 人類噪音校正 (Slide 15)
    # 如果有明顯的口語或語助詞，降低 AI 分數
    human_noises = ['啊', '欸', '真的', '超', '哈哈', '呢', '吧']
    if any(n in text for n in human_noises):
        ai_score -= 15

    # 最終機率限制與隨機微調
    ai_prob = min(max(ai_score, 8), 96)
    return round(ai_prob, 2), burstiness, pp_proxy, ttr, pattern_count

# --- Streamlit UI 介面設計 ---

st.set_page_config(page_title="AI Detector 理論實驗室", layout="wide")

# 套用簡單的 CSS 樣式
st.markdown("""
    <style>
    .main { background-color: #f8fafc; }
    .stMetric { background-color: white; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

st.title("🛡️ AI vs Human 文本辨識系統")
st.caption("基於《AI 偵測技術 — 高階理論篇》：Perplexity, Burstiness & Stylometry")

# 側邊欄：理論說明 (Slide 2)
with st.sidebar:
    st.header("📖 理論基礎")
    st.info("""
    **1. 困惑度 (Perplexity)**
    AI 傾向使用高機率詞彙組合，文字較平順、好預測。
    
    **2. 節奏感 (Burstiness)**
    人類寫作會有明顯的長短句交替；AI 則相對穩定均勻。
    
    **3. 風格統計 (Stylometry)**
    人類會使用更多口語、情緒詞與不規則標點。
    """)

# 主輸入區
input_text = st.text_area("請輸入待測中文文本：", height=280, placeholder="建議輸入 150 字以上的內容以獲得準確結果...")

if st.button("開始分析分析文本", type="primary"):
    if len(input_text.strip()) < 30:
        st.error("❌ 文本太短了！請至少輸入 30 個字。")
    else:
        with st.spinner('正在分析語言特徵...'):
            ai_p, b_val, pp_val, ttr_val, p_count = detect_ai(input_text)
            human_p = round(100 - ai_p, 2)
            
            # 顯示判斷結果
            st.divider()
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.subheader("分析診斷")
                if ai_p > 50:
                    st.error(f"### 🚩 判定結果：AI 生成 ({ai_p}%)")
                    st.write("該文本展現了高度的規律性與模版化特徵。")
                else:
                    st.success(f"### ✅ 判定結果：人類撰寫 ({human_p}%)")
                    st.write("該文本具有明顯的句子長度變化與語言隨機性。")
                
                st.progress(ai_p / 100)

            with res_col2:
                st.subheader("📊 量化指標數據")
                metrics = {
                    "指標項目": ["Burstiness (節奏)", "Perplexity (困惑度)", "Lexical Diversity", "模版詞出現數"],
                    "數值": [f"{b_val:.4f}", f"{pp_val:.4f}", f"{ttr_val:.4f}", p_count]
                }
                st.table(pd.DataFrame(metrics))

            # 額外解釋 (XAI)
            with st.expander("🔍 為什麼模型這樣判斷？"):
                st.write(f"- **節奏分析**：您的 Burstiness 數值為 `{b_val:.4f}`。" + 
                         ("這代表句長變化極小，非常符合 AI 特徵。" if b_val < 0.2 else "長短句交錯明顯，具有人味。"))
                st.write(f"- **語意預測**：Perplexity 代理值為 `{pp_val:.4f}`。" + 
                         ("預測難度低，文字走向符合語言模型傾向。" if pp_val < 18 else "文字組合較為獨特，不易被模型預測。"))

st.divider()
st.caption("作業演示用途 | 本工具提供之機率僅供參考，不具備司法鑑定效力。")