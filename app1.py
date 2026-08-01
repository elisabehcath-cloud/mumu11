import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime
from PIL import Image
import io
import os

# 引入官方最新 Google GenAI SDK
from google import genai
from google.genai import types

# 頁面標題與基本設定
st.set_page_config(page_title="成績管理系統 (含 AI 相機辨識)", page_icon="📸", layout="centered")
st.title("📸 學生成績紀錄 (相機 AI 辨識 + SQLite)")

DB_FILE = "scores.db"

# ---------------------------------------------------------
# 1. 資料庫初始化與輔助函式
# ---------------------------------------------------------
def get_connection():
    return sqlite3.connect(DB_FILE)

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS score_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time_stamp TEXT,
            student_id TEXT,
            student_name TEXT,
            chinese REAL,
            english REAL,
            math REAL,
            social REAL,
            science REAL,
            total_score REAL,
            avg_score REAL
        )
    """)
    conn.commit()
    conn.close()

def load_data():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM score_logs ORDER BY id DESC", conn)
    conn.close()
    return df

def add_record(time_stamp, student_id, student_name, chinese, english, math, social, science, total_score, avg_score):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO score_logs (time_stamp, student_id, student_name, chinese, english, math, social, science, total_score, avg_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (time_stamp, student_id, student_name, chinese, english, math, social, science, total_score, avg_score))
    conn.commit()
    conn.close()

def delete_record(record_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM score_logs WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()

def clear_all_records():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM score_logs")
    conn.commit()
    conn.close()

# ---------------------------------------------------------
# 2. AI 影像辨識學號函式
# ---------------------------------------------------------
def recognize_student_id(image: Image.Image, api_key: str) -> str:
    """使用 Gemini Vision 辨識照片中的學號"""
    try:
        client = genai.Client(api_key=api_key)
        prompt = """
        這是一張學生標籤或學生證的照片。請幫我辨識圖中的『學號』。
        【注意事項】
        1. 請忽略學生姓名、班級、校名等其他無關文字。
        2. 請剔除空格、破折號或特殊符號，僅保留純學號字串（例如：110045 或 S110045）。
        3. 請直接輸出學號結果即可，不需要其他解釋說明。
        4. 若圖片模糊無法辨識，請回傳 "ERROR"。
        """
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[image, prompt]
        )
        result = response.text.strip()
        return "" if "ERROR" in result else result
    except Exception as e:
        st.error(f"⚠️ AI 辨識發生錯誤：{e}")
        return ""

# 初始化資料庫
init_db()
df = load_data()

COLUMN_MAPPING = {
    "id": "ID", "time_stamp": "時間日期", "student_id": "學號", "student_name": "學生姓名",
    "chinese": "國文", "english": "英文", "math": "數學", "social": "社會",
    "science": "自然", "total_score": "總分", "avg_score": "平均分數"
}

# ---------------------------------------------------------
# 3. 側邊欄：API Key 設定
# ---------------------------------------------------------
st.sidebar.header("⚙️ AI 設定")
gemini_api_key = st.sidebar.text_input("輸入 Gemini API Key", type="password", help="用於開啟拍照自動辨識學號功能")

# 初始化 session_state 的學號變數
if "scanned_student_id" not in st.session_state:
    st.session_state.scanned_student_id = ""

# ---------------------------------------------------------
# 4. 主介面分頁
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["➕ 新增紀錄 (拍照/手動)", "📋 資料庫總覽", "📁 匯入/匯出"])

# ---------------------------------------------------------
# Tab 1: 新增紀錄
# ---------------------------------------------------------
with tab1:
    st.subheader("📷 相機拍照辨識學號")
    camera_photo = st.camera_input("拍下學生證或學號標籤")

    if camera_photo:
        if not gemini_api_key:
            st.warning("🔑 請先在左側邊欄輸入 Gemini API Key 才能開啟 AI 辨識功能！")
        else:
            with st.spinner("🤖 AI 正在辨識學號中..."):
                img = Image.open(camera_photo)
                detected_id = recognize_student_id(img, gemini_api_key)
                if detected_id:
                    st.session_state.scanned_student_id = detected_id
                    st.success(f"🎯 成功辨識出學號：**{detected_id}**")
                else:
                    st.error("❌ 無法辨識學號，請重新拍攝或手動輸入。")

    st.markdown("---")
    st.subheader("📥 成績輸入表單")

    with st.form("score_form", clear_on_submit=True):
        current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        st.text_input("填寫時間日期 (自動帶入)", value=current_time_str, disabled=True)

        col_stu1, col_stu2 = st.columns(2)

        existing_students = df["student_name"].dropna().unique().tolist() if not df.empty else []
        existing_ids = df["student_id"].dropna().astype(str).unique().tolist() if not df.empty else []

        with col_stu1:
            student_name_select = st.selectbox("選擇學生姓名（或輸入新學生）", options=["-- 輸入新學生 --"] + existing_students)
            student_name = st.text_input("請輸入新學生姓名") if student_name_select == "-- 輸入新學生 --" else student_name_select

        with col_stu2:
            # 將拍照辨識到的學號作為預設值
            default_id_val = st.session_state.scanned_student_id
            student_id = st.text_input("學號 (可由上方拍照自動帶入)", value=default_id_val)

        st.markdown("#### 請輸入各科分數：")
        c1, c2, c3 = st.columns(3)
        with c1:
            chinese = st.number_input("國文", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
            english = st.number_input("英文", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
        with c2:
            math = st.number_input("數學", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
            social = st.number_input("社會", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
        with c3:
            science = st.number_input("自然", min_value=0.0, max_value=100.0, value=0.0, step=1.0)

        scores = [chinese, english, math, social, science]
        total_score = round(sum(scores), 2)
        avg_score = round(total_score / len(scores), 2)

        st.markdown(f"**📊 總分： `{total_score}` 分 | 平均： `{avg_score}` 分**")

        submit_btn = st.form_submit_button("儲存紀錄", use_container_width=True)

        if submit_btn:
            if not student_name.strip() or not student_id.strip():
                st.warning("⚠️ 請務必填寫學生姓名與學號！")
            else:
                add_record(current_time_str, str(student_id), student_name, chinese, english, math, social, science, total_score, avg_score)
                st.success(f"✅ 已成功儲存【{student_name}】的成績！")
                st.session_state.scanned_student_id = "" # 清除暫存
                st.rerun()

# ---------------------------------------------------------
# Tab 2: 檢視與刪除
# ---------------------------------------------------------
with tab2:
    st.subheader("📋 資料庫紀錄總覽")
    if df.empty:
        st.info("目前尚無任何成績紀錄。")
    else:
        st.dataframe(df.rename(columns=COLUMN_MAPPING), use_container_width=True)
        st.markdown("---")
        st.subheader("🗑️ 刪除紀錄")
        
        delete_options = [f"ID:{row['id']} | {row['time_stamp']} | {row['student_name']} ({row['student_id']})" for _, row in df.iterrows()]
        selected_to_delete = st.selectbox("選擇要刪除的紀錄：", options=delete_options)
        
        if st.button("❌ 刪除選取紀錄", type="primary"):
            selected_id = int(selected_to_delete.split(" | ")[0].replace("ID:", ""))
            delete_record(selected_id)
            st.success("✅ 紀錄已順利刪除！")
            st.rerun()

# ---------------------------------------------------------
# Tab 3: 匯入與匯出
# ---------------------------------------------------------
with tab3:
    st.subheader("📤 匯出 CSV")
    if not df.empty:
        csv_data = df.rename(columns=COLUMN_MAPPING).to_csv(index=False, encoding="utf-8-sig")
        st.download_button("📥 下載成績紀錄 CSV", data=csv_data, file_name=f"scores_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")

    st.markdown("---")
    st.subheader("📥 匯入 CSV")
    uploaded_file = st.file_uploader("選擇要上傳的 CSV 檔", type=["csv"])
    if uploaded_file:
        try:
            import_df = pd.read_csv(uploaded_file)
            inv_map = {v: k for k, v in COLUMN_MAPPING.items()}
            import_df = import_df.rename(columns=inv_map)
            
            mode = st.radio("匯入方式：", ["追加到現有資料庫", "覆蓋並清空現有資料庫"])
            if st.button("🚀 確認匯入"):
                if mode == "覆蓋並清空現有資料庫":
                    clear_all_records()
                conn = get_connection()
                import_df.to_sql("score_logs", conn, if_exists="append", index=False)
                conn.close()
                st.success("✅ 資料匯入成功！")
                st.rerun()
        except Exception as e:
            st.error(f"⚠️ 匯入失敗：{e}")
