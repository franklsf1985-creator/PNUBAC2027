"""登录页和界面语言。账户默认填好，密码从 Streamlit 的 Secrets 读取，不写在代码里。"""
import hmac
import time

import streamlit as st

from i18n import DEFAULT_LANGUAGE, LANGUAGES, translate

USERNAME = "admin"


def t(key, **values):
    """返回当前界面语言的文字。"""
    return translate(st.session_state.ui_language, key, **values)


def _change_language():
    st.session_state.ui_language = st.session_state.language_choice
    st.session_state.error = None


def language_picker():
    """语言选择按钮，登录页和登录后的顶栏都使用它。"""
    st.session_state.setdefault("language_choice", st.session_state.ui_language)
    st.segmented_control(t("language"), list(LANGUAGES), format_func=LANGUAGES.get, key="language_choice",
                         required=True, label_visibility="collapsed", on_change=_change_language)


def show_logo(**options):
    st.html(f'<div class="brand">{t("app_name")}</div>', **options)   # 图标在 style.css 里


def _saved_password():
    """读取 Secrets 里的密码，漏写 [login] 这一行也能识别。没有填写或格式不对时返回空文字。"""
    try:
        secrets = st.secrets.to_dict()
    except FileNotFoundError:
        return ""
    login = secrets.get("login")
    return str((login if isinstance(login, dict) else secrets).get("password", "")).strip()


def require_login():
    """没有登录时只显示登录页，登录成功后才继续运行后面的内容。"""
    if st.session_state.get("logged_in"):
        return
    _, center, _ = st.columns([1, 2.2, 1])
    with center, st.container(key="login_card"):
        language_picker()
        show_logo()
        st.caption(t("login_intro"))
        password = _saved_password()
        if not password:
            st.error(t("no_password"))
            st.markdown(t("set_password"))
            st.code(f'[login]\npassword = "{t("your_password")}"', language="toml")
            st.stop()
        with st.form("login"):
            user = st.text_input(t("account"), value=USERNAME, key="login_account")
            typed = st.text_input(t("password"), type="password", key="login_password")
            submitted = st.form_submit_button(t("log_in"), type="primary", width="stretch")
        if submitted:
            ok = user.strip() == USERNAME and hmac.compare_digest(typed.strip().encode(), password.encode())
            if ok:
                st.session_state.logged_in = True
                st.rerun()
            time.sleep(1)  # 减慢反复猜密码的速度
            st.error(t("login_failed"))
    st.stop()


def log_out():
    """清除所有记录，但保留界面语言。"""
    language = st.session_state.ui_language
    st.session_state.clear()
    st.session_state.ui_language = language


st.session_state.setdefault("ui_language", DEFAULT_LANGUAGE)
