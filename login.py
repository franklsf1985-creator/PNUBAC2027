"""登录页。账户默认填好，密码从 Streamlit 的 Secrets 读取，不写在代码里。"""
import hmac
import time

import streamlit as st

USERNAME = "admin"


def _saved_password():
    try:
        return str(st.secrets["login"]["password"])
    except (KeyError, FileNotFoundError):
        return ""


def require_login():
    """没有登录时只显示登录页，登录成功后才继续运行后面的内容。"""
    if st.session_state.get("logged_in"):
        return
    _, center, _ = st.columns([1, 3, 1])
    with center:
        st.title("AI 评论检测")
        st.caption("判断商品评论是否由 AI 生成，支持中文、英文和韩文。")
        password = _saved_password()
        if not password:
            st.error("还没有设置登录密码。请按安装说明文档，在 secrets.toml 或 Streamlit 的 Secrets 里填写。")
            st.stop()
        with st.form("login"):
            user = st.text_input("账户", value=USERNAME)
            typed = st.text_input("密码", type="password")
            submitted = st.form_submit_button("登录", type="primary", width="stretch")
        if submitted:
            ok = user.strip() == USERNAME and hmac.compare_digest(typed.encode(), password.encode())
            if ok:
                st.session_state.logged_in = True
                st.rerun()
            time.sleep(1)  # 减慢反复猜密码的速度
            st.error("账户或密码不正确")
    st.stop()
