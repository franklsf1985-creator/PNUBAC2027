"""评论的语言判断、长度检查，以及结果有没有把握。单条输入和 Excel 批量检测共用这一套规则。"""
import html
import re

from i18n import translate

LANG_NAMES = {"zh": "中文", "en": "英文", "ko": "韩文"}
# 每条评论的长度上限：中文按字、英文按单词、韩文按字
LIMITS = {"zh": 400, "en": 300, "ko": 600}
SUPPORTED = "中文、英文或韩文"

_HANGUL = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’\-.][A-Za-z0-9]+)*")


def normalize_text(text):
    """去掉网页代码，统一空格、换行和引号的写法。训练和预测都要先做这一步，避免模型靠排版习惯来判断。"""
    text = html.unescape(text)                                 # 例如 &#34; 还原成引号
    text = re.sub(r"<br\s*/?>|\[\[VIDEOID.*?\]\]", " ", text)  # 亚马逊评论里的换行代码和视频编号
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def detect_language(text):
    """返回 'zh' / 'en' / 'ko'，其他语言返回 None。"""
    hangul, han, kana = (len(p.findall(text)) for p in (_HANGUL, _HAN, _KANA))
    words = len(_WORD.findall(text))
    if kana and kana >= hangul:      # 日文
        return None
    if max(hangul, han, words) == 0:
        return None
    if hangul and hangul >= max(han, words):
        return "ko"
    if han >= words:
        return "zh"
    return "en"


def count_length(text, lang):
    """中文/韩文：汉字（韩文字）数 + 夹杂的英文单词和数字；英文：单词数。标点和空格不计。"""
    words = len(_WORD.findall(text))
    if lang == "en":
        return words
    return len(_HANGUL.findall(text)) + len(_HAN.findall(text)) + words


def is_unsure(prob, cutoff):
    """概率在判断标准附近，或者在 50% 和判断标准之间时，模型没有把握。"""
    return min(0.5, cutoff - 0.1) < prob < cutoff + 0.1


def check_review(text, ui_language="zh"):
    """检查一条评论能否检测。返回 dict：ok、lang、length、message；message 使用 ui_language 指定的语言。"""
    text = (text or "").strip()
    if not text:
        return {"ok": False, "lang": None, "length": 0, "message": translate(ui_language, "review_empty")}
    lang = detect_language(text)
    if lang is None:
        return {"ok": False, "lang": None, "length": 0, "message": translate(ui_language, "review_unsupported")}
    length = count_length(text, lang)
    if length > LIMITS[lang]:
        size = translate(ui_language, f"size_{lang}", n=length)
        message = translate(ui_language, "review_too_long", size=size, limit=LIMITS[lang])
        return {"ok": False, "lang": lang, "length": length, "message": message}
    return {"ok": True, "lang": lang, "length": length, "message": ""}
