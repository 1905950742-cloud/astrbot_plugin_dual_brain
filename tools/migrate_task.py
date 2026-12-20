"""从一份人工确认归属的旧任务文件导入。默认仅预览，绝不覆盖新文件。"""

import argparse
import json
import math
import os
import re
import tempfile
from pathlib import Path

from astrbot_plugin_dual_brain.store import STATUS_ACTIVE, STATUS_IDLE, session_key


def migrate(root, umo, apply=False):
    key = session_key(umo)
    folder = Path(root) / "tasks"
    name = re.sub(r"[^0-9A-Za-z_.@-]", "_", umo)[:80]
    src = folder / f"{name}.json"
    dst = folder / f"v2-{key}.json"
    if dst.exists():
        raise FileExistsError("目标已存在，未覆盖")
    data = json.loads(src.read_text(encoding="utf-8-sig"))
    if ("session_key" in data or data.get("status") not in (STATUS_ACTIVE, STATUS_IDLE)
            or not re.fullmatch(r"T[a-f0-9]{8}", str(data.get("task_id", "")))
            or not isinstance(data.get("goal"), str) or not math.isfinite(float(data["touched"]))):
        raise ValueError("格式不是受支持的旧版任务")
    for field in ("decisions", "progress", "files_changed", "pending_issues", "checks"):
        if not isinstance(data.get(field, []), list) or not all(isinstance(s, str) for s in data.get(field, [])):
            raise ValueError("字段格式错误 " + field)
    data["session_key"] = key
    data["previous"] = ""
    if apply:
        # 先写完整临时文件，硬链接创建时若目标已存在会失败，不碰旧文件。
        encoded = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            tmp = Path(f.name)
        try:
            tmp.write_bytes(encoded)
            os.link(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
    return src, dst, data["task_id"], data["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="备份过的插件数据目录")
    parser.add_argument("umo", help="原始完整 AstrBot unified_msg_origin")
    parser.add_argument("--apply", action="store_true", help="已确认旧文件确属本会话，创建新版副本")
    args = parser.parse_args()
    try:
        src, dst, tid, status = migrate(args.root, args.umo, args.apply)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(src, "→", dst, tid, status)
    print("已创建副本，原文件保留。" if args.apply else "仅预览。旧文件名可能冲突，请人工核对归属后再加 --apply。")
