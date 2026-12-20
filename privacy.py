"""在插件发往模型、存入任务和学习样本之前遮盖常见明文凭据。不能替代人工检查。"""

import re

_BEARER = re.compile(r"(?i)(\bbearer\s+)[^\s,;\"'<>]+")
_KEY = re.compile(
    r'''(?ix)((?<![a-z0-9])(?:api[_-]?key|access[_-]?token|refresh[_-]?token|'''
    r'''token|secret|password|passwd|密码|口令|密钥)["']?\s*[:=：]\s*["']?)'''
    r'''[^\s"',;，；}\]]+'''
)
_SK = re.compile(r"(?i)(?<![a-z0-9])sk-[a-z0-9_-]{16,}")


def redact(text):
    text = _BEARER.sub(r"\1已隐藏", str(text or ""))
    text = _KEY.sub(r"\1已隐藏", text)
    return _SK.sub("已隐藏", text)
