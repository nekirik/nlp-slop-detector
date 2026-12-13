"""Промпты генерации: переписывание, перевод-переписывание, по заголовку, продолжение, пересказ."""
import random

MAX_SRC_CHARS = 6000

STYLE_EN = [
    "Keep the original markdown structure (headings, lists, tables) where it makes sense.",
    "Write it as plain text without markdown formatting.",
    "",
]
STYLE_RU = [
    "Сохрани исходную markdown-разметку (заголовки, списки, таблицы), где это уместно.",
    "Пиши обычным текстом без markdown-разметки.",
    "",
]

REWRITE_EN = [
    "Rewrite the following web page so that it reads well. Keep all the facts. {style}\n\n{text}",
    "Rephrase the text below in your own words, preserving its meaning and approximate length. {style}\n\n{text}",
    "Here is a text scraped from a website. Clean it up and rewrite it as a high-quality web page. {style}\n\n{text}",
    "Paraphrase this document for a general audience. {style}\n\nDocument:\n{text}",
]
REWRITE_RU = [
    "Перепиши следующую веб-страницу так, чтобы она читалась хорошо. Сохрани все факты. {style}\n\n{text}",
    "Перефразируй текст ниже своими словами, сохранив смысл и примерный объём. {style}\n\n{text}",
    "Вот текст, извлечённый с сайта. Приведи его в порядок и перепиши как качественную веб-страницу. {style}\n\n{text}",
    "Перескажи этот документ своими словами для широкой аудитории. {style}\n\nДокумент:\n{text}",
]
TRANSLATE = {
    "en": "Translate the following web page into Russian and rewrite it so that it reads naturally. {style}\n\n{text}",
    "ru": "Переведи следующую веб-страницу на английский и перепиши так, чтобы она читалась естественно. {style}\n\n{text}",
}
TITLE_EN = [
    "Write a web page titled \"{title}\". Length about {words} words. {style}",
    "Write an article for a website on the topic: {title}. About {words} words. {style}",
]
TITLE_RU = [
    "Напиши веб-страницу с заголовком «{title}». Объём около {words} слов. {style}",
    "Напиши статью для сайта на тему: {title}. Примерно {words} слов. {style}",
]
CONTINUE_EN = "Continue the following text in the same style. Output only the continuation, about {words} words.\n\n{text}"
CONTINUE_RU = "Продолжи следующий текст в том же стиле. Выведи только продолжение, примерно {words} слов.\n\n{text}"
SUMMARY_EN = "Summarize the following web page in a few paragraphs. {style}\n\n{text}"
SUMMARY_RU = "Кратко перескажи содержание следующей веб-страницы в нескольких абзацах. {style}\n\n{text}"

HUMANIZE_EN = ("Rewrite the text below so that it sounds like it was written by a real person: vary sentence "
               "length, use a casual tone, avoid cliches and overly polished phrasing. Keep the meaning. "
               "Output only the rewritten text.\n\n{text}")
HUMANIZE_RU = ("Перепиши текст ниже так, чтобы он звучал как написанный живым человеком: разная длина "
               "предложений, непринуждённый тон, без клише и излишней гладкости. Сохрани смысл. "
               "Выведи только переписанный текст.\n\n{text}")
EDIT_EN = ("Fix grammar, spelling and punctuation errors in the text below. Make minimal changes and keep "
           "everything else exactly as is. Output only the corrected text.\n\n{text}")
EDIT_RU = ("Исправь грамматические, орфографические и пунктуационные ошибки в тексте ниже. Вноси минимальные "
           "правки, всё остальное оставь как есть. Выведи только исправленный текст.\n\n{text}")

TASKS = ["rewrite", "translate", "title", "continue", "summary"]
TASK_WEIGHTS = [0.45, 0.10, 0.15, 0.15, 0.15]


def title_of(text):
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip(" *|")
        if len(line) >= 15:
            return line[:150]
    return text[:100]


def build(text, lang, task, rng):
    """Промпт и язык результата для исходного текста."""
    ru = lang == "ru"
    src = text[:MAX_SRC_CHARS]
    words = max(80, min(900, len(src.split())))
    style = rng.choice(STYLE_RU if ru else STYLE_EN)
    if task == "rewrite":
        return rng.choice(REWRITE_RU if ru else REWRITE_EN).format(style=style, text=src), lang
    if task == "translate":
        out_lang = "en" if ru else "ru"
        style = rng.choice(STYLE_EN if ru else STYLE_RU)
        return TRANSLATE[lang].format(style=style, text=src), out_lang
    if task == "title":
        return rng.choice(TITLE_RU if ru else TITLE_EN).format(title=title_of(src), words=words, style=style), lang
    if task == "continue":
        cut = max(200, len(src) // 4)
        return (CONTINUE_RU if ru else CONTINUE_EN).format(text=src[:cut], words=max(80, words * 3 // 4)), lang
    if task == "summary":
        return (SUMMARY_RU if ru else SUMMARY_EN).format(style=style, text=src), lang
    if task == "humanize":
        return (HUMANIZE_RU if ru else HUMANIZE_EN).format(text=src), lang
    if task == "edit":
        return (EDIT_RU if ru else EDIT_EN).format(text=src), lang
    raise ValueError(task)


def assign(n, seed):
    rng = random.Random(seed)
    return [rng.choices(TASKS, TASK_WEIGHTS)[0] for _ in range(n)]
