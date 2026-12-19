"""评论文本的语言判断和长度检查。单条输入和 Excel 批量检测共用这一套规则。"""
import re

LANG_NAMES = {"zh": "中文", "en": "英文", "ko": "韩文"}
# 每条评论的长度上限：中文按字、英文按单词、韩文按字
LIMITS = {"zh": 300, "en": 200, "ko": 500}
UNITS = {"zh": "字", "en": "个单词", "ko": "字"}

_HANGUL = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’\-.][A-Za-z0-9]+)*")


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


def check_review(text):
    """检查一条评论能否检测。返回 dict：ok、lang、length、message。"""
    text = (text or "").strip()
    if not text:
        return {"ok": False, "lang": None, "length": 0, "message": "评论为空"}
    lang = detect_language(text)
    if lang is None:
        return {"ok": False, "lang": None, "length": 0, "message": "只支持中文、英文和韩文评论"}
    length = count_length(text, lang)
    if length > LIMITS[lang]:
        message = f"{LANG_NAMES[lang]}评论有 {length} {UNITS[lang]}，超过上限 {LIMITS[lang]} {UNITS[lang]}"
        return {"ok": False, "lang": lang, "length": length, "message": message}
    return {"ok": True, "lang": lang, "length": length, "message": ""}
