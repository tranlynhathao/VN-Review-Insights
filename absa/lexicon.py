"""Keyword and sentiment-word baseline. No learning: word lists applied clause by clause."""
import re
import unicodedata

from .text import clauses, merge_adjacent

ASPECT_WORDS = {
    "BATTERY": "pin|bin|sạc|xạc|sac|mah",
    "CAMERA": "camera|cam|chụp|selfie|quay|ảnh|hình",
    "SCREEN": "màn hình|màn|cảm ứng màn|hiển thị|độ sáng",
    "PERFORMANCE": "mượt|lag|giật|đơ|treo|game|liên quân|chip|cấu hình|hiệu năng|ram|nóng|khựng|chậm",
    "STORAGE": "bộ nhớ|dung lượng|rom|gb|lưu trữ|thẻ nhớ",
    "FEATURES": "vân tay|khuôn mặt|face id|wifi|wf|4g|sóng|loa|âm thanh|mic|bluetooth|cảm ứng|cảm biến|phần mềm|cập nhật|nhạc|tai nghe",
    "DESIGN": "thiết kế|mẫu mã|kiểu dáng|đẹp|mỏng|nhẹ|nặng|màu|viền|cầm|ngoại hình|form|đường may|hình in|size|rộng|chật|vừa",
    "PRICE": "giá|tiền|rẻ|đắt|mắc",
    "SER&ACC": "nhân viên|tư vấn|phục vụ|giao hàng|giao|ship|shipper|đóng gói|shop|bảo hành|phụ kiện|ốp|thế giới di động|tgdđ|cửa hàng|nv",
    "GENERAL": "máy|sản phẩm|điện thoại|đt|dt|nói chung|tổng thể|hài lòng|đáng mua|ưng|hàng",
    "MATERIAL": "vải|chất liệu|chất|cotton|thun|dày|mỏng|mát|mềm",
}

POSITIVE = ("tốt|ok|oke|okay|ổn|đẹp|mượt|nhanh|trâu|nhạy|rõ|nét|hay|ngon|thích|ưng|hài lòng|tuyệt|xịn|"
            "nhiệt tình|thân thiện|vui vẻ|chu đáo|rẻ|hợp lý|phù hợp|đáng|bền|êm|mát|mịn|chắc chắn|cẩn thận|khá|được|to|sắc nét|good")
NEGATIVE = ("kém|tệ|lỗi|lag|giật|đơ|chậm|nóng|mờ|yếu|hao|tụt|đắt|mắc|thất vọng|chán|xấu|rè|khựng|treo|liệt|"
            "hỏng|hư|bực|dở|lỏng|sai|thiếu|phí|buồn|khó chịu|rộng|chật|nhăn|phai|rách|chỉ thừa")
NEUTRAL = "bình thường|bt|bthg|tạm|tạm được|tạm ổn|cũng được|cũng đc|không quá|trung bình"
NEGATOR = "không|ko|kh|k|hông|hong|chẳng|chả|chưa|đéo"


def strip_accents(text):
    """Drop Vietnamese tone and vowel marks, one output character per input character."""
    out = []
    for c in text:
        base = unicodedata.normalize("NFD", c)[0]
        out.append({"đ": "d", "Đ": "D"}.get(base, base))
    return "".join(out)


def _pattern(words, accented):
    if not accented:
        words = strip_accents(words)
    return re.compile(rf"(?<!\w)(?:{words})(?!\w)")


def _compile(accented):
    return (
        {a: _pattern(w, accented) for a, w in ASPECT_WORDS.items()},
        _pattern(POSITIVE, accented),
        _pattern(NEGATIVE, accented),
        _pattern(NEUTRAL, accented),
        _pattern(NEGATOR, accented),
    )


_WITH, _WITHOUT = _compile(True), _compile(False)


def has_accents(text):
    letters = [c for c in text if c.isalpha()]
    marked = sum(strip_accents(c) != c for c in letters)
    return marked > 0.05 * len(letters) if letters else True


def sentiment(clause, accented):
    _, pos, neg, neu, negator = _WITH if accented else _WITHOUT
    if neu.search(clause):
        return "neutral"
    score = 0
    for pattern, sign in ((pos, 1), (neg, -1)):
        for m in pattern.finditer(clause):
            before = clause[:m.start()].split()[-2:]
            flipped = any(negator.fullmatch(w) for w in before)
            score += -sign if flipped else sign
    return "positive" if score > 0 else "negative" if score < 0 else None


def predict(text, aspects):
    accented = has_accents(unicodedata.normalize("NFC", text))
    table = (_WITH if accented else _WITHOUT)[0]
    spans = []
    for start, end in clauses(text):
        clause = text[start:end].lower()
        if not accented:
            clause = strip_accents(clause)
        polarity = sentiment(clause, accented)
        if polarity is None:
            continue
        found = [a for a in aspects if table[a].search(clause)]
        # GENERAL is a fallback for clauses that name the product and nothing more specific.
        if len(found) > 1 and "GENERAL" in found:
            found.remove("GENERAL")
        spans += [[start, end, a, polarity] for a in found]
    return merge_adjacent(text, spans)
