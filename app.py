"""AI 评论检测网页。本地运行：streamlit run app.py

网页上显示的文字都在 i18n.py 里，t("名称") 会取出当前界面语言的版本。
"""
import traceback
from pathlib import Path

import pandas as pd
import streamlit as st

from excel_io import guess_review_column, read_excel, to_excel_bytes
from i18n import DEFAULT_LANGUAGE
from llm_explain import PROVIDERS, ReasonWriter, looks_like_key
from login import language_picker, log_out, require_login, show_logo, t
from text_rules import LIMITS, check_review, detect_language, is_unsure

MODEL_DIR = Path(__file__).parent / "model"
TEMPLATE = Path(__file__).parent / "review_template.xlsx"   # 提供下载的 Excel 模板
MAX_ROWS = 100  # 一个 Excel 最多检测多少条评论
EXAMPLES = {   # 首页的示例，点击后填进输入框
    "English": "This phone case offers excellent protection and a sleek, modern design. The buttons are responsive, "
               "and the fit is perfect. I highly recommend it to anyone looking for quality and value.",
    "中文": "用了一个礼拜，壳子手感还行，就是按键有点紧，边上还掉了点漆，这个价位凑合用吧",
    "한국어": "배송은 빨랐는데 포장이 좀 별로였어요ㅠ 고기는 생각보다 신선하고 구워 먹으니 괜찮네요. 가격 생각하면 재구매할 듯",
}

state = st.session_state
state.setdefault("ui_language", DEFAULT_LANGUAGE)
state.setdefault("history", [])      # 已完成的检测，按时间顺序
state.setdefault("pending", None)    # 刚提交、等待检测的内容
state.setdefault("error", None)
state.setdefault("upload_id", 0)     # 加 1 就会清空上传框
state.setdefault("scrolls", 0)       # 页面自动滚动过几次，见 scroll_to_latest
state.setdefault("has_new", False)   # 刚得到新的结果，显示完页面后滚动到它的位置

st.set_page_config(page_title=t("app_name"), page_icon="🔍")
st.html(Path(__file__).parent / "style.css")
st.html(f"""<style>:root {{ --choose-file: "{t('choose_file')}"; --drop-file: "{t('drop_file')}";
        --word-break: {"normal" if state.ui_language == "zh" else "keep-all"}; }}</style>""")


@st.cache_resource(show_spinner=False)
def load_detector():
    from detector import ReviewDetector  # 导入 PyTorch 较慢，放在这里可以让页面先显示出来
    return ReviewDetector(MODEL_DIR)


def limit_text():
    return t("limits", **LIMITS)


def is_ai(prob):
    """AI 概率达到训练时选定的判断标准（cutoff），就判定为AI生成或AI辅助。"""
    return prob >= load_detector().cutoff


def verdict(prob):
    return t("judged_ai") if is_ai(prob) else t("judged_human")


def is_short(check):
    """评论比训练时用的最短长度还短，结果不太可靠。"""
    return check["length"] < load_detector().meta.get("min_length", 0)


def excel_verdict(prob, check):
    """Excel 里的检测结论，结果不太可靠时在后面注明。"""
    mark = "short_mark" if is_short(check) else "low_confidence" if is_unsure(prob, load_detector().cutoff) else None
    return verdict(prob) + (t(mark) if mark else "")


def cutoff_note():
    return t("cutoff_note", cutoff=f"{load_detector().cutoff:.0%}")


def join_sentences(*sentences):
    """把几句话连成一段，中文的句子之间不加空格。"""
    return ("" if state.ui_language == "zh" else " ").join(s for s in sentences if s)


def error_text(error):
    return t(error.key, **error.values)


# ---------------------------------------------------------------- 提交与检测

def submit_text():
    text = state.review_text.strip()
    check = check_review(text, state.ui_language)
    state.error = None if check["ok"] else check["message"]
    if check["ok"]:
        state.pending = {"kind": "text", "text": text}
        state.review_text = ""
        state.provider = None   # 每次新的检测都重新询问是否需要大模型


def submit_excel(name, df, column):
    state.error = None
    state.pending = {"kind": "excel", "name": name, "df": df, "column": column}
    state.upload_id += 1
    state.provider = None


def start_over():
    """回到刚登录后的页面：清空记录和输入的内容，保留登录状态和界面语言。"""
    for entry in state.history:
        entry["writer"].stop()
    state.update(history=[], pending=None, error=None, review_text="", mode="text", provider=None)
    state.upload_id += 1


def leave():
    start_over()
    log_out()


def scroll_to_latest():
    """把页面滚动到最新的一次检测，避免它被底部的输入区挡住。"""
    state.scrolls += 1   # 每次的内容不同，浏览器才会再运行一次这段代码
    st.html(f"""<script>/* {state.scrolls} */
        setTimeout(() => [...document.querySelectorAll('[class*="st-key-sent_"]')].at(-1)
            ?.scrollIntoView({{behavior: "smooth", block: "start"}}), 200);</script>""", unsafe_allow_javascript=True)


def detect_text(job):
    with st.spinner(t("checking")):
        prob = load_detector().predict([job["text"]])[0]
    return {**job, "prob": prob, "writer": ReasonWriter({0: (job["text"], prob)}, load_detector().cutoff, brief=False)}


def detect_excel(job):
    """检测每一行。probs 的键是行号，没有检测的行不在里面。"""
    texts = ["" if v is None or v != v else str(v).strip() for v in job["df"][job["column"]]]
    rows = [i for i, text in enumerate(texts) if check_review(text)["ok"]]
    bar = st.progress(0.0, t("checking"))
    probs = load_detector().predict(
        [texts[i] for i in rows],
        on_progress=lambda done, total: bar.progress(done / total, t("checking_n", done=done, total=total)),
    )
    bar.empty()
    writer = ReasonWriter({i: (texts[i], prob) for i, prob in zip(rows, probs)}, load_detector().cutoff, brief=True)
    return {**job, "texts": texts, "probs": dict(zip(rows, probs)), "writer": writer}


def result_table(entry):
    """在用户原来的表格后面加上结果列，列名和内容使用当前界面语言。"""
    df, rows, writer = entry["df"].copy(), range(len(entry["df"])), entry["writer"]
    checks = [check_review(text, state.ui_language) for text in entry["texts"]]
    df[t("col_probability")] = [entry["probs"].get(i) for i in rows]
    df[t("col_verdict")] = [
        excel_verdict(entry["probs"][i], checks[i]) if i in entry["probs"]
        else t("not_checked_why", why=checks[i]["message"]) for i in rows]
    if writer.reasons:
        reasons, failed = writer.in_language(state.ui_language), writer.failed
        df[t("col_reason")] = [
            reasons.get(i) or (t("reason_failed", why=error_text(failed[i])) if i in failed else "") for i in rows]
    else:
        df = df.drop(columns=t("col_reason"), errors="ignore")
    return df


# ---------------------------------------------------------------- 显示结果

def show_entry(entry, index):
    """显示一次检测：右边是用户发出的内容，下面是结果卡片。"""
    lang = detect_language(entry["text"]) if entry["kind"] == "text" else ""
    with st.container(key=f"sent_{index}_{lang}"):   # 韩文评论按词换行，见 style.css
        if entry["kind"] == "text":
            st.text(entry["text"])
        else:
            st.text(t("file_sent", name=entry["name"], n=len(entry["df"])))
    if "prob" in entry or "probs" in entry:
        with st.container(key=f"result_{index}"):
            if entry["kind"] == "text":
                show_text_result(entry, index)
            else:
                show_excel_result(entry, index)


def show_text_result(entry, index):
    writer, now = entry["writer"], entry["writer"].state()
    prob, check, cutoff = entry["prob"], check_review(entry["text"]), load_detector().cutoff
    notes = [t(f"size_{check['lang']}", n=check["length"]), cutoff_note()]
    if is_unsure(prob, cutoff):
        notes.append(t("unsure"))
    if is_short(check):
        notes.append(t("short_review"))
    st.html(f"""
        <div class="verdict-top">
          <span class="verdict-label">{t("ai_probability")}</span>
          <span class="verdict-number">{prob:.2%}</span>
          <span class="tag {'ai' if is_ai(prob) else 'human'}">{verdict(prob)}</span>
        </div>
        <div class="scale-row">
          <span>{t("scale_human")}</span>
          <div class="scale" role="img" aria-label="{t("ai_probability")} {prob:.2%}"
               style="background:linear-gradient(90deg, var(--human), #e6eaf0 {cutoff:.0%}, var(--ai))">
            <b style="left:{cutoff:.0%}"></b><i style="left:{prob:.2%}"></i></div>
          <span>{t("scale_ai")}</span>
        </div>
        <div class="verdict-note">{" · ".join(notes)}</div>""")
    if writer.reasons or now.running:
        st.divider()
        show_progress(writer, now, reason_title)
    show_problems(entry, index)
    if writer.reasons:
        st.markdown(writer.in_language(state.ui_language)[0])


def show_excel_result(entry, index):
    writer, now = entry["writer"], entry["writer"].state()
    probs = list(entry["probs"].values())
    ai = sum(is_ai(p) for p in probs)
    skipped = len(entry["df"]) - len(probs)
    stats = {"checked": len(probs), "judged_ai": ai, "judged_human": len(probs) - ai, "not_checked": skipped}
    st.html('<div class="stats">' + "".join(f"<div><span>{t(k)}</span><b>{v}</b></div>" for k, v in stats.items()) + "</div>")
    st.caption(join_sentences(cutoff_note(), t("skipped_note", column=t("col_verdict")) if skipped else ""))

    df, prob_col = result_table(entry), t("col_probability")
    # 网页上只预览关键的几列，下载的 Excel 保留全部原始列
    shown = [c for c in (entry["column"], prob_col, t("col_verdict"), t("col_reason")) if c in df]
    on_phone = "Mobile" in st.context.headers.get("User-Agent", "")   # 手机屏幕窄，前两列缩小，让检测结论也能看到
    st.dataframe(df, hide_index=True, column_order=shown, column_config={
        entry["column"]: st.column_config.Column(width=80 if on_phone else "medium"),
        prob_col: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1, width=110 if on_phone else None)})
    if now.running and not now.translating:
        show_progress(writer, now, progress_bar)
    show_problems(entry, index)
    if writer.failed:
        st.warning(t("failed_note", n=len(writer.failed), why=error_text(next(iter(writer.failed.values())))))
    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button(t("download_reasons" if writer.reasons else "download"), to_excel_bytes(df, prob_col),
                           t("result_file", name=Path(entry["name"]).stem),
                           key=f"download_{index}", icon=":material/download:", on_click="ignore")
        if now.running and now.translating:
            show_progress(writer, now, lambda writer: st.html(working(writer)))


# ---------------------------------------------------------------- 大模型的判断依据

def show_progress(writer, before, draw):
    """用 draw 显示后台的进度，每秒更新一次。before 是显示这条结果之前的状态，
    状态变了（又写好一种语言，或者全部结束），就刷新整个页面。"""
    @st.fragment(run_every=1 if before.running else None)   # 每秒只重新运行这个函数，不影响页面的其他部分
    def update():
        if writer.state() != before:
            st.rerun()
        draw(writer)

    update()


def working(writer):
    """一行小字，说明后台正在做什么。"""
    done, total = writer.progress
    if not writer.translating:
        text = t("analyzing", name=writer.llm["provider"])
    else:   # 正在看的语言还没有写好时，说明写好后会自动显示
        text = t("preparing_this" if writer.missing(state.ui_language) else "preparing_others")
        text += f" {done} / {total}" if writer.brief else ""
    return f'<span class="working">{text}</span>'


def reason_title(writer):
    """单条评论的依据标题，后台还在工作时，右边显示进度。"""
    title = t("reason_title", name=writer.written_by or writer.llm["provider"])
    st.html(f'<div class="reason-title"><b>{title}</b>{working(writer) if writer.running else ""}</div>')


def progress_bar(writer):
    """检测 Excel 时，依据写好了多少条。"""
    done, total = writer.progress
    st.progress(done / max(total, 1), t("explaining_n", done=done, total=total))


def show_problems(entry, index):
    """没有翻译成功时说明原因，并可以重试。"""
    writer = entry["writer"]
    if writer.running:
        return
    if writer.missing(state.ui_language):
        st.warning(t("not_translated", why=error_text(writer.not_translated.get(state.ui_language) or writer.error)))
        st.button(t("translate_again"), key=f"translate_{index}", on_click=writer.start, args=(writer.llm, state.ui_language))
    if writer.error and entry is not state.history[-1]:   # 最新一次检测的错误，显示在填写 Key 的地方
        st.warning(t("reason_failed", why=error_text(writer.error)))


def show_llm_panel(entry):
    """检测完成后才出现：选择大模型、输入 API Key、生成依据。可以不用。"""
    is_text, writer = entry["kind"] == "text", entry["writer"]
    if not writer.reviews:
        return
    with st.container(key="llm_panel"):
        question = "ask_excel" if not is_text else "ask_ai" if is_ai(entry["prob"]) else "ask_human"
        st.markdown(f"**{t(question)}**")
        st.caption(join_sentences(t("llm_hint"), "" if is_text else t("llm_hint_excel")))
        provider = st.pills(t("choose_llm"), list(PROVIDERS), key="provider", label_visibility="collapsed")
        if not provider:
            return
        info = PROVIDERS[provider]
        site = next(iter(info["sites"]))
        if len(info["sites"]) > 1:
            site = st.segmented_control(t("site"), list(info["sites"]), format_func=lambda s: t(f"site_{s}"), default=site,
                                        key=f"site_{provider}", required=True)
        left, right = st.columns([3, 2])
        api_key = left.text_input(f"{provider} API Key", type="password", key=f"key_{provider}", help=t("key_help")).strip()
        model = right.text_input(t("model_name"), info["model"], key=f"model_{provider}").strip()
        st.caption(t("get_key", url=info["key_url"]))
        llm = {"provider": provider, "api_key": api_key, "model": model, "site": site}

        writing = writer.running and not writer.translating
        label = (t("writing") if writing else t("retry_failed", n=len(writer.failed)) if writer.failed
                 else t("explain_again" if writer.reasons else "explain"))
        clicked = st.button(label, key="explain", type="primary", icon="spinner" if writing else None,
                            disabled=writer.running or not model)
        if api_key and not looks_like_key(api_key):
            st.error(t("err_key"))
        elif clicked and not api_key:
            st.error(t("key_missing"))
        elif clicked:
            writer.start(llm, state.ui_language, again=not writer.failed)   # 有失败的评论时只重试这些，不重复付费
            st.rerun()
        elif writer.error and writer.llm == llm:   # 修改 Key 或换一个大模型以后，不再显示原来的错误
            wrong_site = writer.error.key == "err_key" and len(info["sites"]) > 1
            st.error(join_sentences(error_text(writer.error), t("other_site") if wrong_site else ""))


# ---------------------------------------------------------------- 输入区

def show_home():
    """还没有检测记录时的首页标题。"""
    st.html(f'<div class="hero"><h1>{t("hero_title")}</h1><p>{t("hero_text")}</p></div>')


def use_example(text):
    state.review_text = text
    state.mode = "text"
    state.error = None


def show_composer(docked):
    """输入区。docked 表示固定在页面底部，这时高度要小一些。"""
    with st.container(key="composer"):
        body = st.container()   # 上面放输入框或上传框
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            mode = st.segmented_control(t("input_mode"), ["text", "excel"], format_func=lambda m: t(f"mode_{m}"),
                                        default="text", key="mode", required=True, label_visibility="collapsed")
            actions = st.container(key="actions", horizontal=True, width="content")   # 右下角放按钮
        with body:
            if mode == "text":
                st.text_area(t("review"), key="review_text", height=68 if docked else 110, label_visibility="collapsed",
                             placeholder=t("placeholder", limits=limit_text()))
                actions.button(t("check"), key="check_text", type="primary", on_click=submit_text)
            else:
                key = f"upload_{state.upload_id}"
                file = st.file_uploader(t("excel_file", n=MAX_ROWS), type="xlsx", key=key,
                                        label_visibility="collapsed" if state.get(key) else "visible")   # 选好文件后省出一行
                if file:
                    show_excel_options(file, actions)
                else:
                    actions.download_button(t("template"), TEMPLATE.read_bytes(), t("template_file"), key="template",
                                            icon=":material/download:", on_click="ignore")
            if state.error:
                st.error(state.error)
        if docked:
            actions.button(t("start_over"), key="start_over", on_click=start_over)


def show_excel_options(file, actions):
    try:
        df = read_excel(file)
    except Exception:
        st.error(t("excel_unreadable"))
        return
    if df.empty:
        st.error(t("excel_empty"))
        return
    if len(df) > MAX_ROWS:
        st.error(t("excel_too_many", n=len(df), limit=MAX_ROWS))
        return
    columns = list(df.columns)
    column = st.selectbox(t("which_column"), columns, index=columns.index(guess_review_column(df)))
    st.caption(t("excel_count", n=len(df), limits=limit_text()))
    actions.button(t("check"), key="check_excel", type="primary", on_click=submit_excel, args=(file.name, df, column))


# ---------------------------------------------------------------- 页面

require_login()

with st.container(key="topbar", horizontal=True, horizontal_alignment="distribute"):
    show_logo(width="content")
    with st.container(key="menu", horizontal=True, width="content", vertical_alignment="center"):
        language_picker()
        with st.popover(t("menu"), type="tertiary", icon=":material/menu:"):
            about = st.container()   # 模型加载完再填写
            st.button(t("log_out"), key="log_out", icon=":material/logout:", width="stretch", on_click=leave)

if not (MODEL_DIR / "finetuned_weights.safetensors").exists():
    st.error(t("no_model"))
    st.stop()

with st.spinner(t("loading_model")):
    try:
        meta = load_detector().meta
    except Exception as error:   # 多半是下载模型时网络中断，刷新网页会重新下载
        traceback.print_exc()    # 完整的错误写进日志，在 Streamlit 的 Manage app 里可以看到
        st.error(t("load_failed", why=f"{type(error).__name__}: {error}"[:200]))
        st.stop()
with about:
    st.markdown(f"**{t('about_model')}**")
    st.markdown(t("about_train", n=meta["train_size"]) + "\n\n"
                + t("about_accuracy", n=meta["test_size"], acc=f"{meta['test_accuracy']:.1%}"))
    if "human_accuracy" in meta:
        st.markdown(t("about_rates", human=f"{meta['human_accuracy']:.1%}", ai=f"{meta['ai_accuracy']:.1%}"))
    for lang, (size, acc) in meta.get("by_language", {}).items():
        st.caption(t("about_language", lang=t(f"lang_{lang}"), acc=f"{acc:.1%}", n=size))
    st.caption(t("disclaimer"))
if meta["is_demo"]:
    st.warning(t("demo_warning"))

for index, entry in enumerate(state.history):
    show_entry(entry, index)

if state.pending:
    job, state.pending = state.pending, None
    show_entry(job, len(state.history))
    scroll_to_latest()
    state.history.append(detect_text(job) if job["kind"] == "text" else detect_excel(job))
    state.has_new = True
    st.rerun()

if state.history:
    writer = state.history[-1]["writer"]
    if writer.is_new:
        writer.is_new, state.has_new = False, True
    show_llm_panel(state.history[-1])
    with st.bottom:   # 有记录后，输入区固定在页面底部
        show_composer(docked=True)
    if state.has_new:
        scroll_to_latest()
        state.has_new = False
else:
    show_home()
    show_composer(docked=False)
    with st.container(key="examples", horizontal=True, horizontal_alignment="center", vertical_alignment="center"):
        st.caption(t("try_example"), width="content")
        for name, text in EXAMPLES.items():
            st.button(name, key=f"example_{name}", on_click=use_example, args=(text,))
