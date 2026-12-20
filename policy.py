"""路由与统计。状态按 AstrBot 会话维护，每轮最多请求一次判官。"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from . import gate, router
from .privacy import redact
from .store import read_json, write_json

logger = logging.getLogger(__name__)
SCHEMA = read_json(Path(__file__).with_name("_conf_schema.json"), {})
REVIEW = "verify_review.json"


def settings(config):
    """以插件面板为唯一默认值来源，保留 0 秒冷却和 0 宽灰区。"""
    out = {}
    for key, spec in SCHEMA.items():
        default = spec["default"]
        value = (config or {}).get(key, default)
        try:
            if isinstance(default, bool):
                if str(value).lower() not in ("true", "false", "0", "1"):
                    raise ValueError
                value = str(value).lower() in ("true", "1")
            elif isinstance(default, (int, float)):
                value = type(default)(value)
                minimum = {"gate_threshold": -2, "gate_gray_margin": 0.0, "cooldown": 0,
                           "failure_cooldown": 0, "max_out_chars": 128}.get(key, 1)
                if not math.isfinite(value) or value < minimum:
                    raise ValueError
            elif not isinstance(value, str):
                raise ValueError
            else:
                value = value.strip()
                if "options" in spec and value not in spec["options"]:
                    raise ValueError
            out[key] = value
        except (TypeError, ValueError, OverflowError):
            logger.warning("配置 %s 无效，采用默认值", key)
            out[key] = default
    return out


@dataclass
class Session:
    until: float = 0
    cooldown_until: float = 0
    streak: int = 0
    direction: bool | None = None
    last_text: str = ""
    last_route: tuple | None = None
    last_trace: dict = field(default_factory=dict)
    routing: asyncio.Lock = field(default_factory=asyncio.Lock)
    working: asyncio.Lock = field(default_factory=asyncio.Lock)

    def switch(self, keep_seconds=0):
        self.until = time.monotonic() + keep_seconds if keep_seconds else 0
        self.reset()

    def reset(self):
        self.streak = 0
        self.direction = None

    @property
    def cooling(self):
        return max(0, math.ceil(self.cooldown_until - time.monotonic()))


class Policy:
    def __init__(self, cfg, root, lookup):
        self.cfg, self.root, self.lookup = cfg, Path(root), lookup
        self.sessions = OrderedDict()
        self.keywords = [k.strip() for k in cfg["keywords"].replace("，", ",").split(",") if k.strip()]
        self.keep = cfg["switch_keep_min"] * 60 if cfg["switch_mode"] else 0
        self.judge = None
        self.retry_after = 0

    def session(self, umo):
        if not isinstance(umo, str) or not umo.strip():
            raise ValueError("缺少会话标识")
        if umo not in self.sessions:
            if len(self.sessions) >= 512:
                for key, state in list(self.sessions.items()):
                    if not state.routing.locked() and not state.working.locked():
                        del self.sessions[key]
                        if len(self.sessions) < 512:
                            break
            self.sessions[umo] = Session()
        self.sessions.move_to_end(umo)
        return self.sessions[umo]

    def refresh(self):
        self.retry_after = 0
        if self.judge:
            self.judge.refresh()

    async def _check(self, text):
        try:
            if time.monotonic() < self.retry_after:
                return gate.Verdict(None, None, "backoff")
            if self.judge is None:
                self.judge = gate.build_gate(self.cfg, self.root, self.lookup)
            if self.judge is None:
                raise RuntimeError("判官未就绪")
            return await asyncio.wait_for(
                self.judge.decide_async(text[:400], self.cfg["gate_threshold"]),
                self.cfg["gate_timeout"],
            )
        except Exception as exc:
            self.retry_after = time.monotonic() + 5
            logger.warning("判官不可用，保持规则原判 (%s)", type(exc).__name__)
            return gate.Verdict(None, None, "error")

    async def decide(self, text, umo):
        session = self.session(umo)
        async with session.routing:
            return await self._route(redact(text).strip(), session)

    async def _route(self, text, session):
        cfg = self.cfg
        rule, why = router.decide(text, keywords=self.keywords, min_chars=cfg["min_chars"],
                                  allow_auto=cfg["enable_auto"])
        if why == "force":
            if router.strip_force(text):
                session.switch(self.keep)
                return True, why
            session.reset()
            return False, "empty"
        if why in ("auto_off", "declined") or not text:
            session.reset()
            return False, why
        session.last_text = text[:401]
        if session.until and session.until <= time.monotonic():
            session.switch()
        on = bool(session.until)
        if router.is_exit(text):
            session.switch()
            return False, "switch:off"
        if cfg["quiet_questions"] and router.quick_question(text):
            session.reset()
            return False, "main_only"
        if session.cooling or session.working.locked():
            session.reset()
            return False, "cooldown" if session.cooling else "busy"
        learned = None
        if cfg["enable_gate"]:
            try:
                learned = gate.check_learned(self.root, text)
            except (OSError, ValueError):
                logger.warning("学习样本不可读，保留规则原判")
                session.reset()
                return rule, why
        if learned is None and not rule and (
                why == "soft_chat" or router.is_soft_chat(text) or len(text) < 3):
            session.reset()
            return False, "switch:keep" if on else "soft_chat"
        continuation = on and not rule
        if continuation and learned is None:
            if len(text) < cfg["switch_min_chars"]:
                session.reset()
                return False, "switch:keep"
            # 开关提供任务先验。关掉判官时只有明确继续指令才能沿用。
            rule = router.followup(text)
            why = "switch:on" if rule else "switch:uncertain"
        verify = cfg["verify_mode"] == "every" or (
            cfg["verify_mode"] == "maintain" and continuation)
        if cfg["enable_gate"] and (learned is not None or verify or not rule or continuation):
            verdict = (gate.Verdict(learned, None, "learned") if learned is not None
                       else await self._check(text))
            final, reason = self._resolve(session, rule, why, verdict, verify, text)
            gate.log_decision(self.root, verdict, final=final, reason=reason,
                              text=text if cfg["log_gate_text"] else None)
        else:
            session.reset()
            final, reason = rule, why
        # 只根据最终结论续期，判官否决的规则不会新开任务。
        if final:
            session.until = time.monotonic() + self.keep if self.keep else 0
        return final, reason

    def _resolve(self, session, rule, why, verdict, verify, text):
        judge = verdict.need
        if judge is None:
            session.reset()
            return rule, why
        if not verify:
            session.reset()
            return (judge, "gate:" + verdict.backend) if judge != rule else (rule, why)
        different = judge != rule
        if different:
            session.streak = session.streak + 1 if session.direction == judge else 1
            session.direction = judge
        flip = different and (session.streak >= self.cfg["verify_flip"] or verdict.backend == "learned")
        if flip or not different:
            session.reset()
        try:
            self._record(rule, why, verdict, flip, text)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("复核记录写入失败 (%s)", type(exc).__name__)
        return (judge, "judge:" + verdict.backend) if flip else (rule, why)

    def _record(self, rule, why, verdict, flip, text):
        path = self.root / "stats.json"
        stats = read_json(path, {})
        key = "agree" if rule == verdict.need else "disagree"
        stats[key] = stats.get(key, 0) + 1
        stats["flip"] = stats.get("flip", 0) + int(flip)
        entry = f"{why.split(':')[0]} {int(rule)}→{int(verdict.need)} {verdict.backend}"
        stats["recent"] = (stats.get("recent", []) + [entry + (" *" if flip else "")])[-5:]
        write_json(path, stats)
        if (key == "agree" or not self.cfg["review_enabled"] or
                verdict.backend == "learned" or len(text) > 400):
            return
        rows = self.reviews()
        rows.append({
            "id": max((row["id"] for row in rows), default=0) + 1,
            "t": time.time(), "text": text, "state": rule, "why": why, "judge": verdict.need,
            "score": verdict.score, "backend": verdict.backend, "status": "pending", "flip": flip,
        })
        write_json(self.root / REVIEW, rows[-200:])

    def reviews(self):
        rows = read_json(self.root / REVIEW, [])
        # 为旧版无编号记录分配稳定编号，之后的复盘不会因排序变化而学错句子。
        last = max((r.get("id", 0) for r in rows), default=0)
        changed = False
        for row in rows:
            if "id" not in row:
                last += 1
                row["id"] = last
                changed = True
        if changed:
            write_json(self.root / REVIEW, rows)
        return rows

    def mark(self, idx, accept):
        rows = self.reviews()
        for row in rows:
            if row["id"] == idx and row["status"] == "pending":
                target = row["judge" if accept else "state"]
                gate.learn(self.root, row["text"], is_task=target)
                self.refresh()
                row["status"] = "accepted" if accept else "overturned"
                row["learned_as"] = "TASK" if target else "CHAT"
                write_json(self.root / REVIEW, rows)
                return row
        return None
