"""双脑的任务工作区：只记住「正在进行的这个任务」，不进长期记忆。

一份 JSON 一个会话，路径 data/plugin_data/astrbot_plugin_dual_brain/tasks/<会话摘要>.json。
字段按设计方案来：task_id / goal / status / decisions / progress / files_changed /
pending_issues / last_aux。状态只有两个：REASONING_IDLE（闲聊）和 REASONING_ACTIVE（这个任务在推）。

写盘用临时文件替换，损坏时停止写入并报告错误，保留原文件。
"""

from __future__ import annotations

from copy import deepcopy

import hashlib
import json
import logging
import os
import tempfile
import re
import time
import uuid
from pathlib import Path

STATUS_IDLE = "REASONING_IDLE"
STATUS_ACTIVE = "REASONING_ACTIVE"

MAX_ITEMS = 12          # 每类最多留几条，旧的自然挤掉
MAX_ITEM_CHARS = 240
STALE_SECONDS = 6 * 3600  # 六小时没动的任务算过期，下次问 GPT 时重新开

COMPACT_AT = 9          # 一类攒到这么多条就压一次
KEEP_RECENT = 4         # 压缩时留最近几条原文
COMPACT_CHARS = 420     # 压出来的那一行最多多长


def _clip(text, limit=MAX_ITEM_CHARS):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text[:limit]


def write_json(path, data):
    """单进程内在事件循环上串行更新，临时文件与目标同目录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=1, allow_nan=False)
            f.flush()
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path, default):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default
    if not isinstance(data, type(default)):
        raise ValueError("JSON 根节点类型不正确")
    return data


def session_key(umo):
    if not isinstance(umo, str) or not umo.strip():
        raise ValueError("缺少会话标识")
    return hashlib.sha256(umo.encode()).hexdigest()


class Workspace:
    """一个会话的任务工作区。"""

    def __init__(self, root, umo, clock=time.time):
        self.root = Path(root)
        self.key = session_key(umo)
        # 旧文件名会截断并把所有特殊字符替换成下划线，不能自动认领。
        self.path = self.root / "tasks" / f"v2-{self.key}.json"
        self.clock = clock
        self.data = self._load()

    # ───────── 存取 ─────────
    def _load(self):
        data = read_json(self.path, {})
        if data and (data.get("session_key") != self.key
                     or data.get("status") not in (STATUS_ACTIVE, STATUS_IDLE)
                     or not re.fullmatch(r"T[a-f0-9]{8,32}", str(data.get("task_id")))):
            raise ValueError("无法核实工作区归属或格式")
        return data

    def save(self):
        if self.data:
            write_json(self.path, self.data)

    # ───────── 状态 ─────────
    @property
    def task_id(self):
        return self.data.get("task_id") or ""

    @property
    def active(self):
        if self.data.get("status") != STATUS_ACTIVE:
            return False
        return not self.stale

    @property
    def stale(self):
        return bool(self.data) and self.clock() - float(self.data.get("touched") or 0) >= STALE_SECONDS

    @property
    def project(self):
        return self.data.get("project", "") if self.active else ""

    @property
    def projects(self):
        return self.data.get("projects", {})

    def bind_project(self, name):
        """命名当前任务，或用项目名新建工作区。禁止覆盖已存在的项目。"""
        self.maybe_archive()
        name = " ".join(name.split())
        if not name or len(name) > 40:
            raise ValueError("项目名需为 1 到 40 字。")
        if name == self.project:
            return
        if self.project:
            raise ValueError("已有活动项目，请先挂起或完成它。")
        if name in self.projects:
            raise ValueError("项目已存在，请用 /gpt 继续 项目名。")
        if len(self.projects) >= 30:
            raise ValueError("本会话已有 30 个项目，未覆盖已有记录。")
        if not self.active:
            self.start(name, project=name)
            return
        self.data["project"] = name
        self.touch()
        self.save()

    def resume(self, name=""):
        self.maybe_archive()
        if self.active:
            raise ValueError("当前任务尚未收尾，请先挂起或完成它。")
        name = " ".join(name.split())
        if not name and self.projects:
            name = max(self.projects, key=lambda key: self.projects[key]["closed"])
        if name not in self.projects:
            raise ValueError("未找到这个项目，请用 /gpt 项目 查看本会话的列表。")
        card = self.projects[name]
        self.start(card["goal"], project=name, saved=card)

    def start(self, goal, *, project="", saved=None):
        """开一个新任务（只在上一个任务已归档时建立）。"""
        self.maybe_archive()
        if self.active:
            raise ValueError("请先归档当前任务")
        self.data = {
            "session_key": self.key,
            "projects": self.projects,
            "project": project,
            "previous": self.data.get("previous", ""),
            "previous_is_project": self.data.get("previous_is_project", False),
            "task_id": "T" + uuid.uuid4().hex,
            "goal": _clip(goal, 400),
            "status": STATUS_ACTIVE,
            "started": self.clock(),
            "touched": self.clock(),
            "decisions": [],
            "progress": [],
            "files_changed": [],
            "pending_issues": [],
            "last_aux": "",
            "checks": [],
        }
        if saved:
            for key in ("decisions", "progress", "files_changed", "pending_issues", "checks", "last_aux"):
                self.data[key] = deepcopy(saved[key])
            self.data["resumed_from"] = saved["task_id"]
        self.save()
        return self.data["task_id"]

    def ensure(self, goal):
        """有在推的任务就往里塞，没有就开一个。"""
        if not self.active:
            return self.start(goal)
        self.touch()
        return self.task_id

    def touch(self):
        if self.data:
            self.data["touched"] = self.clock()

    # ───────── 归档 ─────────
    def maybe_archive(self):
        """六小时没动的活跃任务：直接归档，别让它一直假装还在推。"""
        if self.data.get("status") != STATUS_ACTIVE or not self.stale:
            return None
        return self.finish(summary=self.digest(), reason="6 小时没动，自动归档")

    def digest(self):
        """给人看的一段任务现状（收尾摘要的素材）。"""
        if not self.data:
            return ""
        d = self.data
        parts = [f"目标：{d.get('goal') or '-'}"]
        for key, label in (
            ("decisions", "已定"),
            ("progress", "进度"),
            ("files_changed", "改过"),
            ("pending_issues", "卡住"),
            ("checks", "验证"),
        ):
            items = d.get(key) or []
            if items:
                parts.append(f"{label}：" + "；".join(items))
        if d.get("last_aux"):
            parts.append(f"上次辅助脑：{d['last_aux']}")
        return "\n".join(parts)

    def finish(self, summary="", reason="手动收尾"):
        """收尾：落一份归档（json + markdown 一行），工作区回到 IDLE。"""
        if self.data.get("status") != STATUS_ACTIVE:
            return None
        self.compact_all()
        d = self.data
        rec = {
            "session_key": self.key,
            "task_id": d.get("task_id"),
            "project": d.get("project", ""),
            "resumed_from": d.get("resumed_from", ""),
            "goal": d.get("goal"),
            "started": d.get("started"),
            "closed": self.clock(),
            "reason": reason,
            "summary": _clip(summary, 1200),
            "decisions": d.get("decisions") or [],
            "progress": d.get("progress") or [],
            "files_changed": d.get("files_changed") or [],
            "pending_issues": d.get("pending_issues") or [],
            "checks": d.get("checks") or [],
            "last_aux": d.get("last_aux") or "",
        }
        # 先确保持久化成功，再将工作区改成 IDLE。索引只用于人工浏览。
        arch = self.root / "archive"
        # 归档带独立任务 ID，缩短前缀以兼容 Windows 深层目录。
        target = arch / f"{self.key[:12]}-{rec['task_id']}.json"
        write_json(target, rec)
        if rec["project"]:
            # 项目快照只含此任务，永不把其他项目或推测性摘要复制为决策。
            d.setdefault("projects", {})[rec["project"]] = deepcopy(rec)
        d["previous_is_project"] = bool(rec["project"])
        d["previous"] = _clip(f"{rec['goal']} ｜ {rec['summary']}", 400)
        d["status"] = STATUS_IDLE
        d["archived"] = rec["task_id"]
        d["touched"] = self.clock()
        self.save()
        self._append_index(arch, rec)
        return rec

    @staticmethod
    def _append_index(arch, rec):
        try:
            line = (
                f"- {time.strftime('%Y-%m-%d %H:%M', time.localtime(rec['closed']))} "
                f"[{rec['task_id']}] {rec.get('goal') or '-'} ｜ {rec.get('reason')}"
                + (f" ｜ {rec['summary'].splitlines()[0][:80]}" if rec.get("summary") else "")
                + "\n"
            )
            with (arch / "tasks.md").open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            logging.getLogger(__name__).warning("任务已归档，索引更新失败")

    # ───────── 记账 ─────────
    def note(self, section, text):
        text = _clip(text)
        if not text or section not in ("decisions", "progress", "files_changed", "pending_issues", "checks"):
            return
        bucket = self.data.setdefault(section, [])
        if text in bucket:
            return
        bucket.append(text)
        del bucket[:-MAX_ITEMS]
        self._compact(section)
        self.touch()

    def _compact(self, section):
        """旧条目压成一行摘要：攒到 COMPACT_AT 条就把最早那几条并掉，只留最近几条原文。

        做法是拼接而不是调模型——便宜、可预测，也不会因为压缩再把结论改掉。
        """
        bucket = self.data.get(section) or []
        if len(bucket) < COMPACT_AT:
            return
        head, tail = bucket[:-KEEP_RECENT], bucket[-KEEP_RECENT:]
        body = "；".join(item.lstrip("①②③④⑤⑥⑦⑧⑨⑩ ") for item in head)
        squeezed = _clip(f"早期（已压缩）：{body}", COMPACT_CHARS)
        self.data[section] = [squeezed] + tail

    def compact_all(self):
        for section in ("decisions", "progress", "files_changed", "pending_issues", "checks"):
            self._compact(section)

    def set_last_aux(self, summary):
        if not self.data:
            return
        self.data["last_aux"] = _clip(summary, 600)
        self.touch()

    # ───────── 给辅助脑看的卡片 ─────────
    def summary(self, limit=1400):
        if not self.active:
            return ""
        d = self.data
        lines = [
            f"task_id: {d.get('task_id') or '-'}",
            f"status: {d.get('status') or '-'}",
            f"goal: {d.get('goal') or '-'}",
        ]
        if self.project:
            lines.insert(0, f"项目名: {self.project}")
        for key, label in (
            ("decisions", "已定决策"),
            ("progress", "进度"),
            ("files_changed", "改过的文件"),
            ("pending_issues", "待办/卡住"),
            ("checks", "验证"),
        ):
            items = d.get(key) or []
            if items:
                lines.append(f"{label}:")
                # 每类保留最近的现场，避免长决策把最新进度、风险全部挤出卡片。
                lines.append("  " + "；".join(items[-3:])[-140:])
        if d.get("last_aux"):
            lines.append(f"上一次辅助建议（待核实）: {d['last_aux'][:180]}")
        text = "\n".join(lines)
        return text[:limit]
