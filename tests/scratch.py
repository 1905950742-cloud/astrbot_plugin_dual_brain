"""在测试目录内创建独立的空目录，沿用工作区访问权限。"""
import shutil
import uuid
from pathlib import Path


def scratch(case):
    parent = Path(__file__).resolve().parent
    target = parent / ("test-data-" + uuid.uuid4().hex)
    target.mkdir()

    def cleanup():
        if target.resolve().parent == parent and not target.is_symlink():
            shutil.rmtree(target)

    case.addCleanup(cleanup)
    return target
