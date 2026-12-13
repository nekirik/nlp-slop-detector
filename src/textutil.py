"""Общие функции: язык по алфавиту, домен из URL, конвертация HTML в markdown."""
import re
from urllib.parse import urlsplit

_CYR = re.compile(r"[а-яёА-ЯЁ]")
_LAT = re.compile(r"[a-zA-Z]")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def lang_of(text):
    """en / ru / other по доле кириллицы и латиницы среди букв."""
    sample = text[:5000]
    cyr = len(_CYR.findall(sample))
    lat = len(_LAT.findall(sample))
    letters = sum(ch.isalpha() for ch in sample) or 1
    if cyr / letters > 0.5:
        return "ru"
    if lat / letters > 0.5:
        return "en"
    return "other"


def lid_of(text):
    """Код языка по langdetect на первых 2000 символах."""
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0
    try:
        return detect(text[:2000])
    except Exception:
        return "unk"


def domain_of(url):
    host = urlsplit(url).netloc.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def html_to_markdown(html):
    """Основной контент страницы (readability) в markdown (html2text)."""
    import html2text
    from readability import Document

    html = _CTRL.sub("", html)
    try:
        doc = Document(html)
        title = doc.short_title()
        body = doc.summary(html_partial=True)
        h = html2text.HTML2Text()
        h.ignore_links = True
        h.ignore_images = True
        h.body_width = 0
        text = h.handle(body).strip()
    except Exception:
        return ""
    if title and title not in text[:300]:
        text = f"# {title}\n\n{text}"
    return text
