"""AI 评论检测网页。本地运行：streamlit run app.py"""
from pathlib import Path

import streamlit as st

from excel_io import PROB_COL, REASON_COL, VERDICT_COL, guess_review_column, read_excel, to_excel_bytes
from llm_explain import PROVIDERS, KeyOrModelError, LLMClient
from login import require_login
from text_rules import LANG_NAMES, LIMITS, UNITS, check_review

MODEL_DIR = Path(__file__).parent / "model"
MAX_ROWS = 100  # 一个 Excel 最多检测多少条评论
LIMIT_TEXT = "、".join(f"{LANG_NAMES[k]} {LIMITS[k]} {UNITS[k]}" for k in LIMITS)

st.set_page_config(page_title="AI 评论检测", page_icon="🔍")
state = st.session_state
state.setdefault("history", [])      # 已完成的检测，按时间顺序
state.setdefault("pending", None)    # 刚提交、等待检测的内容
state.setdefault("error", None)
state.setdefault("upload_id", 0)     # 加 1 就会清空上传框


@st.cache_resource(show_spinner="正在加载 Laya 模型，第一次打开需要下载约 650MB，请稍等几分钟……")
def load_detector():
    from detector import ReviewDetector  # 导入 PyTorch 较慢，放在这里可以让页面先显示出来
    return ReviewDetector(MODEL_DIR)


def verdict(prob):
    return "疑似 AI 生成" if prob >= 0.5 else "疑似真人撰写"


# ---------------------------------------------------------------- 提交与检测

def submit_text():
    text = state.review_text.strip()
    check = check_review(text)
    state.error = None if check["ok"] else check["message"]
    if check["ok"]:
        state.pending = {"kind": "text", "text": text}
        state.review_text = ""


def submit_excel(name, df, column):
    state.error = None
    state.pending = {"kind": "excel", "name": name, "df": df, "column": column}
    state.upload_id += 1


def detect_text(job):
    with st.spinner("正在检测……"):
        prob = load_detector().predict([job["text"]])[0]
    return {**job, "prob": prob, "reason": None}


def detect_excel(job):
    df = job["df"].copy()
    texts = ["" if v is None or v != v else str(v).strip() for v in df[job["column"]]]
    checks = [check_review(t) for t in texts]
    valid = [i for i, c in enumerate(checks) if c["ok"]]
    bar = st.progress(0.0, "正在检测……")
    probs = load_detector().predict(
        [texts[i] for i in valid],
        on_progress=lambda done, total: bar.progress(done / total, f"正在检测：{done} / {total}"),
    )
    bar.empty()
    by_row = dict(zip(valid, probs))
    df[PROB_COL] = [by_row.get(i) for i in range(len(df))]
    df[VERDICT_COL] = [verdict(by_row[i]) if i in by_row else f"未检测：{checks[i]['message']}"
                       for i in range(len(df))]
    df = df.drop(columns=REASON_COL, errors="ignore")
    return {**job, "df": df, "items": [(i, texts[i], by_row[i]) for i in valid],
            "reasons": {}, "failed": {}, "excel": to_excel_bytes(df)}


# ---------------------------------------------------------------- 显示结果

def show_entry(entry, index):
    with st.chat_message("user"):
        if entry["kind"] == "text":
            st.text(entry["text"])
        else:
            st.text(f"📄 {entry['name']}（{len(entry['df'])} 条评论）")
    if "prob" not in entry and "items" not in entry:
        return
    with st.chat_message("assistant"):
        if entry["kind"] == "text":
            st.metric("AI 生成概率", f"{entry['prob']:.2%}")
            st.progress(entry["prob"])
            st.markdown(f"检测结论：**{verdict(entry['prob'])}**")
            if entry["reason"]:
                st.markdown(f"**判断依据（{entry['reason_by']}）**")
                st.markdown(entry["reason"])
        else:
            probs = [p for _, _, p in entry["items"]]
            skipped = len(entry["df"]) - len(probs)
            st.markdown(f"检测了 **{len(probs)}** 条，其中 **{sum(p >= 0.5 for p in probs)}** 条疑似 AI 生成。"
                        + (f"另有 {skipped} 条未检测，原因见“{VERDICT_COL}”列。" if skipped else ""))
            # 网页上只预览关键的几列，下载的 Excel 保留全部原始列
            shown = [c for c in (entry["column"], PROB_COL, VERDICT_COL, REASON_COL) if c in entry["df"]]
            st.dataframe(entry["df"], hide_index=True, column_order=shown, column_config={
                entry["column"]: st.column_config.Column(width="medium"),
                PROB_COL: st.column_config.NumberColumn(format="percent")})
            if entry["failed"]:
                st.warning(f"有 {len(entry['failed'])} 条评论没有生成依据：{next(iter(entry['failed'].values()))}")
            label = "下载结果 Excel（含判断依据）" if entry["reasons"] else "下载结果 Excel"
            st.download_button(label, entry["excel"], f"检测结果_{Path(entry['name']).stem}.xlsx",
                               key=f"download_{index}", icon=":material/download:", on_click="ignore")


def show_llm_panel(entry):
    """检测完成后才出现：选择大模型、输入 API Key、生成依据。可以不用。"""
    is_text = entry["kind"] == "text"
    if not is_text and not entry["items"]:
        return
    with st.container(border=True):
        guess = "真人写的" if is_text and entry["prob"] < 0.5 else " AI 生成的"
        st.markdown(f"**想了解为什么疑似是{guess}吗？**")
        st.caption("请选择一个大模型并输入它的 API Key，由大模型根据 Laya 给出的概率说明依据。"
                   + ("" if is_text else "依据会写进结果 Excel。") + "不需要可以跳过。")
        left, right = st.columns(2)
        provider = left.selectbox("大模型", list(PROVIDERS))
        info = PROVIDERS[provider]
        model = right.text_input("模型名", info["model"], key=f"model_{provider}").strip()
        sites = list(info["sites"])
        site = sites[0]
        if len(sites) > 1:
            site = st.radio("账号所属站点（两个站点的 Key 不能混用）", sites, horizontal=True, key=f"site_{provider}")
        api_key = st.text_input("API Key", type="password", key=f"key_{provider}",
                                help="只在本次打开网页期间使用，不会保存。").strip()
        st.caption(f"还没有 Key？到 {info['key_url']} 申请。调用大模型由对应厂商收费。")
        if not is_text and entry["failed"]:
            label = f"重试失败的 {len(entry['failed'])} 条"
        else:
            label = "重新生成依据" if entry["reason" if is_text else "reasons"] else "生成依据"
        if not st.button(label, disabled=not model):
            return
        if not api_key:
            st.error("请先输入 API Key")
            return
        try:
            client = LLMClient(provider, api_key, model, site)
            if is_text:
                with st.spinner(f"{provider} 正在分析……"):
                    entry["reason"] = client.explain(entry["text"], entry["prob"])
                entry["reason_by"] = provider
            else:
                explain_excel(client, entry)
        except (KeyOrModelError, RuntimeError) as e:
            st.error(str(e))
            return
    st.rerun()


def explain_excel(client, entry):
    # 上次有失败的评论时只重试这些，已经生成的不再重复付费
    items = [item for item in entry["items"] if not entry["failed"] or item[0] in entry["failed"]]
    bar = st.progress(0.0, f"正在生成依据：0 / {len(items)}")
    reasons, errors = client.explain_many(
        [(text, prob) for _, text, prob in items],
        on_progress=lambda done, total: bar.progress(done / total, f"正在生成依据：{done} / {total}"),
    )
    if len(errors) == len(items):
        raise RuntimeError(errors[0])
    entry["reasons"].update({item[0]: r for item, r in zip(items, reasons) if r})
    entry["failed"] = {items[k][0]: message for k, message in errors.items()}
    df = entry["df"]
    df[REASON_COL] = [entry["reasons"].get(i) or (f"生成失败：{entry['failed'][i]}" if i in entry["failed"] else "")
                      for i in range(len(df))]
    entry["excel"] = to_excel_bytes(df)


# ---------------------------------------------------------------- 输入区

def show_composer():
    with st.container(border=True):
        mode = st.segmented_control("输入方式", ["输入评论", "上传 Excel"], default="输入评论",
                                    required=True, label_visibility="collapsed")
        if mode == "输入评论":
            st.text_area("评论内容", key="review_text", height=120, label_visibility="collapsed",
                         placeholder="在这里输入或粘贴一条商品评论，然后点击“确定”")
            st.caption(f"单条评论上限：{LIMIT_TEXT}")
            st.button("确定", type="primary", on_click=submit_text)
        else:
            file = st.file_uploader(f"Excel 文件（.xlsx，每行一条评论，最多 {MAX_ROWS} 条）", type="xlsx",
                                    key=f"upload_{state.upload_id}")
            if file:
                show_excel_options(file)
        if state.error:
            st.error(state.error)


def show_excel_options(file):
    try:
        df = read_excel(file)
    except Exception:
        st.error("无法读取这个文件，请确认它是 .xlsx 格式且没有设置密码")
        return
    if df.empty:
        st.error("第一个工作表里没有数据")
        return
    if len(df) > MAX_ROWS:
        st.error(f"表中有 {len(df)} 条评论，超过上限 {MAX_ROWS} 条，请拆分后再上传")
        return
    columns = list(df.columns)
    column = st.selectbox("评论在哪一列？", columns, index=columns.index(guess_review_column(df)))
    st.caption(f"共 {len(df)} 条。单条评论上限：{LIMIT_TEXT}，超过上限的评论不检测，会在结果里注明。")
    st.button("确定", type="primary", on_click=submit_excel, args=(file.name, df, column))


# ---------------------------------------------------------------- 页面

require_login()

st.title("AI 评论检测")
st.caption("判断一条中文、英文或韩文商品评论由 AI 生成的概率。结果由模型推测，仅供参考。")

if not (MODEL_DIR / "finetuned_weights.safetensors").exists():
    st.error("没有找到训练好的模型。请先运行 train_laya.ipynb，它会把模型保存到 streamlit_app/model 文件夹。")
    st.stop()

detector = load_detector()
if detector.meta["is_demo"]:
    st.warning("当前模型是用少量演示数据训练的，只用来测试程序，检测结果没有参考意义。")

for index, entry in enumerate(state.history):
    show_entry(entry, index)

if state.pending:
    job, state.pending = state.pending, None
    show_entry(job, len(state.history))
    with st.chat_message("assistant"):
        state.history.append(detect_text(job) if job["kind"] == "text" else detect_excel(job))
    st.rerun()

if state.history:
    show_llm_panel(state.history[-1])

show_composer()

with st.sidebar:
    st.subheader("关于模型")
    meta = detector.meta
    st.markdown(f"Laya 多语言版，用 {meta['train_size']} 条评论微调。\n\n"
                f"在 {meta['test_size']} 条没有参与训练的评论上，准确率为 {meta['test_accuracy']:.1%}。")
    if state.history and st.button("清空记录"):
        state.history = []
        st.rerun()
    if st.button("退出登录"):
        state.clear()
        st.rerun()
