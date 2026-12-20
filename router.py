"""规则路由：什么时候值得惊动辅助脑。

设计方案里明确不做「每轮让模型判断要不要问 GPT」——那等于每句话都多花一次钱多等一次。
这里全是便宜规则：强制词 > 技术名词+动作 > 长交代/粘贴日志。命中才问，没命中就当闲聊。

2026-12-14 调整：主人聊天全是短句，按长度判断等于永不触发。改成
「技术名词 + 动作意图」的合取规则：只有真正在交代一件技术活时才惊动 GPT。
"""

from __future__ import annotations

import re

# 技术名词：出现即说明这段在谈技术，不是撒娇。越靠前越硬。
STRONG_TECH = (
    "插件", "代码", "脚本", "重构", "报错", "traceback", "异常", "崩溃", "日志",
    "架构", "接口", "api", "数据库", "sql", "部署", "配置", "算法", "性能",
    "内存", "端口", "权限", "依赖", "缓存", "prompt", "提示词", "模型", "token",
    "python", "js", "smali", "逆向", "编译", "函数", "变量", "正则", "编码",
    "git", "docker", "linux", "windows", "路径", "文件", "目录", "协议", "服务器",
    "hook", "回调", "线程", "进程", "环境变量", "虚拟环境", "venv", "pip", "白名单",
    "双脑", "工作区", "astrbot", "qq", "napcat", "snowluma",
)

# 动作意图：想让它做点什么 / 想知道为什么。单有它不触发（"为什么呀" 是撒娇）。
ACTION_WORDS = (
    "帮我", "帮忙", "改", "写", "装", "安装", "查", "看看", "看下", "修", "调",
    "排查", "分析", "优化", "重构", "实现", "设计", "部署", "启动", "重启",
    "怎么", "为什么", "为啥", "能不能", "要不要", "还是", "有没有", "生效",
    "失败", "不工作", "不动", "动不了", "报错", "冲突", "覆盖", "选型", "对比",
    "评估", "在哪", "哪了", "放到", "放哪", "找不到", "没反应", "卡住", "卡在",
    "掉线", "连不上", "断开", "登录不上", "啥意思", "什么意思", "怎么用", "对不对",
)

# 一眼就是技术材料的原样信号：出现一个就足够
HARD_MARKERS = (
    "traceback (most recent call last)", "traceback", "error:", "exception",
    "exit code", "c:\\", "/usr/", "syntaxerror",
    "keyerror", "typeerror", "valueerror", "attributeerror", "importerror",
    "module not found", "no such file", "permission denied",
)

# 弱信号：两个以上，或配一个动作意图，才算
CODE_MARKERS = (
    "def ", "import ", "class ", "{", "()", "===", "null", "404", "500", "403", "401",
)

# 手动强制：/gpt 后面带任务；@gpt 同理；自然语言「问问 GPT」也算
COMMAND = re.compile(r"^\s*[/／]?gpt(?=\s|$)", re.I)
FORCE = re.compile(
    r"^\s*(?:[/／](?:gpt|问问)|@gpt)(?=\s|$|[，,。:：])"
    r"|问问\s*(?:gpt|辅助脑|另一个脑)"
    r"|(?:让|叫)\s*(?:gpt|辅助脑)\s*(?:想想|看看|分析)", re.I
)
DECLINE = re.compile(r"(?:别|不必|不要|不用|禁止|无需|不准|先不)\s*(?:再|去)?\s*(?:问问?|让|叫|调(?:用)?)?\s*(?:gpt|辅助脑|另一个脑)", re.I)


# 明确「这不是活，别叫它」的句子：情绪、撒娇、记人。命中就压掉自动触发。
SOFT_SKIP = (
    "想你", "抱抱", "亲亲", "晚安", "早安", "哈哈", "呜呜", "累", "困", "饿",
    "喜欢你", "爱我", "生气", "难过", "开心", "陪我", "哄我", "唱歌", "讲故事",
    "烦", "郁闷", "难受", "心情", "聊天", "说说话",
)


def is_force(text):
    return bool(FORCE.search(text or "") and not DECLINE.search(text or ""))


def strip_force(text):
    """把 /gpt 这类前缀摘掉，剩下的才是任务本身。"""
    return FORCE.sub("", text or "", count=1).strip(" \t\r\n，,。:：")


def quick_question(text):
    """短知识问答优先主脑。只压低自动咨询频率，绝不用于启动辩论。"""
    text = (text or "").strip()
    if not text or is_force(text):
        return False
    if re.search(r"双脑辩论|启动辩论|进入辩论|后台思考|辩论模式", text):
        return True
    if len(text) > 120 or "\n" in text or _count(text.lower(), HARD_MARKERS):
        return False
    if re.search(r"排查|定位|修复|帮我(?:写|改|设计|调试)|重构|迁移|报错|崩溃|异常|失败|冲突|复现|连不上", text):
        return False
    return bool(re.search(
        r"什么是|是什么|什么意思|有啥区别|有什么区别|的区别|有什么不同|为什么|为啥|如何理解|怎么理解|"
        r"怎么用|怎么选|怎么配置|怎么设置|怎么安装|怎么样|在哪[里儿]?|能不能用|有什么用|有什么好处|"
        r"简单(?:说|介绍|分析|讲)|解释(?:一下|下)?|讲讲|科普|原理|想一想|想想看|认真想想", text
    ))


def keyword_hit(text, keywords):
    low = (text or "").lower()
    return _count(low, keywords)


def _count(text, words):
    def match(word):
        word = word.lower()
        if word.isascii() and word.isalpha():
            return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text)
        return word in text
    return [w for w in words if w and match(w)]


def looks_soft(text):
    return bool(_count((text or "").lower(), SOFT_SKIP))


def decide(text, *, keywords=None, min_chars=240, allow_auto=True):
    """→ (要不要问, 原因)。force 永远有效，auto 受开关和门槛限制。

    短句友好的判定顺序：
      1. force（/gpt、问问 GPT）
      2. 短闲聊 → 跳过，明确技术动作与报错优先
      3. 技术名词 ≥2 个
      4. 技术名词 ≥1 且 动作意图 ≥1
      5. 出现代码/报错原样痕迹 → 直接算
      6. 超长交代（>= min_chars）且有动作意图
    """
    text = text or ""
    if DECLINE.search(text):
        return False, "declined"
    if is_force(text):
        return True, "force"
    if not allow_auto:
        return False, "auto_off"

    low = text.lower()

    tech = _count(low, STRONG_TECH)
    if keywords:
        tech = list(dict.fromkeys(tech + [k.lower() for k in keyword_hit(text, keywords)]))
    act = _count(low, ACTION_WORDS)
    hard = _count(low, HARD_MARKERS)
    code = _count(low, CODE_MARKERS)

    if hard:
        return True, "material:" + "/".join(hard[:2])
    if len(text) <= 30 and looks_soft(text) and not (tech and act):
        return False, "soft_chat"
    if len(tech) >= 2:
        return True, "tech:" + "/".join(tech[:3])
    if tech and act:
        return True, "tech+act:" + "/".join(tech[:2] + act[:2])
    if code and (len(code) >= 2 or act):
        return True, "code:" + "/".join(code[:2])
    if len(text) >= max(1, int(min_chars)) and act:
        return True, "long_task:" + "/".join(act[:2])
    return False, "chat"


# ───────── 开关状态机的两个轻判定（不花钱、不走向量） ─────────
EXIT_WORDS = (
    "收尾", "不做了", "先这样", "先到这", "到此为止", "结束吧", "干完了", "搞定了",
    "不用了", "先停", "回头再说", "下次再说", "先歇", "收工",
    "工作结束", "结束了", "完事了", "完事", "弄完了", "搞定啦", "休息吧",
)

# 一眼就是闲聊的短句（任务态里遇到它：不改状态，但这句不惊动辅助脑）
SHORT_CHAT = (
    "在吗", "忙吗", "睡吗", "吃了吗", "晚安", "早安", "哈喽", "嗯嗯", "好的",
    "谢谢", "爱你", "想你", "抱抱", "亲亲", "陪我", "哄我",
)


def is_exit(text):
    """「这事先收了」——按分句看：任一分句够短且含退出语才算。
    AstrBot 会把连续几条消息合并成一句，所以整句长度不能当门。"""
    t = (text or "").strip()
    if not t:
        return False
    for part in re.split(r"[，,。.!！?？;；\n\r]+|\s+", t):
        part = part.strip()
        if not part or len(part) > 12:
            continue
        if any(part.endswith(w + suffix) for w in EXIT_WORDS for suffix in ("", "了", "吧", "啦", "啊")):
            if any(word in part for word in ("为什么", "为啥", "怎么", "不能", "不要", "别")):
                continue
            return True
    return False


def is_soft_chat(text):
    """任务态里的一句闲聊：短、而且明显不是在派活。"""
    t = (text or "").strip()
    if not t or len(t) > 14:
        return False
    if looks_soft(t):
        return True
    low = t.lower()
    return any(w in low for w in SHORT_CHAT)


def followup(text):
    """任务态且没有判官时，只接受有明确继续意图的交代。"""
    return any(s in text for s in ("继续改", "按刚才", "接着写", "下一步怎么", "按这个方案",
                                 "再试一次", "重新分析", "再优化", "继续排查", "补上测试"))
