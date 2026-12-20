"""在 AstrBot 4.30.3 Python 环境运行。SDK 使用真实对象，模型和记忆使用本地替身。"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from astrbot.api.event import AstrMessageEvent
from astrbot.api.message_components import At, AtAll, Plain, Reply
from astrbot.core.platform.astrbot_message import AstrBotMessage, Group, MessageMember
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata
from astrbot.core.provider.entities import ProviderRequest, TokenUsage
from astrbot.core.star.star_handler import star_handlers_registry

from astrbot_plugin_dual_brain import main, gate, store
from scratch import scratch


def message(text="帮我改插件", group=False, parts=None, wake=False, admin=False, platform="aiocqhttp", sid="01"):
    msg = AstrBotMessage()
    msg.type = MessageType.GROUP_MESSAGE if group else MessageType.FRIEND_MESSAGE
    msg.self_id = "42"
    msg.message_id = "test"
    msg.message = (parts or []) + [Plain(text)]
    msg.message_str = text
    msg.group = Group("100") if group else None
    msg.sender = MessageMember("99", "tester")
    e = AstrMessageEvent(text, msg, PlatformMetadata(platform, "test", "test"), sid)
    e.role = "admin" if admin else "member"
    e.is_at_or_wake_command = wake
    return e


class SDK(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.base = scratch(self)
        self.root = self.base / "astrbot_plugin_dual_brain"
        self.resp = SimpleNamespace(
            completion_text='{"summary":"判断","opinion_level":"CRITICAL","pending_issues":["未验证"]}',
            usage=TokenUsage(input_other=20, input_cached=3, output=8),
        )
        self.send = AsyncMock(return_value=self.resp)
        self.memory = SimpleNamespace(search_memories=AsyncMock(return_value=[]), add_memory=AsyncMock())
        meta = SimpleNamespace(star_cls=SimpleNamespace(initializer=SimpleNamespace(memory_engine=self.memory)))
        self.context = SimpleNamespace(get_provider_by_id=Mock(return_value=SimpleNamespace(text_chat=self.send)),
                                       get_registered_star=Mock(return_value=meta))
        self.plugin = self.make()

    def make(self, **cfg):
        with patch.object(main, "get_astrbot_plugin_data_path", return_value=self.base):
            p = main.DualBrain(self.context, {"aux_provider_id": "test/model", **cfg})
        p.policy.judge = Mock()
        p.policy.judge.decide_async = AsyncMock(return_value=gate.Verdict(True, 0.06, "hybrid-llm"))
        return p

    async def command(self, body, admin=True, group=False):
        e = message("gpt " + body, group=group, wake=True, admin=admin)
        result = [r async for r in self.plugin.gpt_cmd(e)]
        return result[0].chain[0].text

    async def turn(self, e):
        req = ProviderRequest(prompt=e.message_str)
        await self.plugin.pre_stream(e)
        await self.plugin.on_req(e, req)
        return req

    def test_registration(self):
        handlers = star_handlers_registry.get_handlers_by_module_name(main.__name__)
        names = {h.handler_name for h in handlers}
        expected = {"pre_stream", "on_req", "group_address_gate", "gpt_cmd", "mark_aux_reply"}
        self.assertTrue(expected.issubset(names), names)

    async def test_group_disallowed(self):
        for parts, wake in (([AtAll()],True),([At(qq="all")],False),([At(qq=12)],True),
                            ([Reply(id=2,sender_id=12)],True),([],False)):
            e = message(group=True, parts=parts, wake=wake)
            await self.plugin.group_address_gate(e)
            self.assertEqual(e.call_llm, bool(parts))
            req = await self.turn(e)
            self.assertFalse(req.system_prompt)
            self.assertIsNone(e.get_extra("enable_streaming"))
            result = [r async for r in self.plugin.ask_gpt(e, "改一下插件")]
            self.assertIn("不允许", result[0])
        self.assertFalse(self.plugin.policy.sessions)
        self.send.assert_not_awaited()
        self.plugin.policy.judge.decide_async.assert_not_awaited()

    def test_direct_and_reply(self):
        for parts in ([At(qq=42)], [Reply(id=1, sender_id=42)], [AtAll(), At(qq="42")]):
            self.assertTrue(self.plugin._allow_here(message(group=True, parts=parts)))
        self.assertTrue(self.make(reply_at_all=True)._allow_here(message(group=True, parts=[AtAll()])))
        self.assertTrue(self.plugin._allow_here(message("大肥鱼，帮我改插件", group=True)))
        self.assertFalse(self.plugin._allow_here(message("xjazmin123，改下代码", group=True)))
        self.assertTrue(self.plugin._allow_here(message(group=True, wake=True)))

    def test_group_errors_closed(self):
        e = message(group=True, wake=True)
        e.get_messages = Mock(side_effect=RuntimeError)
        self.assertFalse(self.plugin._allow_here(e))

    async def test_hooks_reuse_and_assemble(self):
        e = message()
        req = ProviderRequest(prompt=e.message_str, system_prompt="原有规则")
        await asyncio.gather(self.plugin.pre_stream(e), self.plugin.pre_stream(e))
        await asyncio.gather(self.plugin.on_req(e,req), self.plugin.on_req(e,req))
        await self.plugin.on_req(e,req)
        assembled = await req.assemble_context()
        self.assertIn(main.NO_USER, str(assembled))
        self.assertEqual(req.prompt, e.message_str)
        self.assertEqual(req.system_prompt.count(main.RULES_BLOCK), 1)
        self.assertEqual(len(req.extra_user_content_parts), 1)
        self.assertFalse(e.get_extra("enable_streaming"))
        tool = [r async for r in self.plugin.ask_gpt(e, "再检查一遍")]
        self.assertIn("判断", tool[0])
        self.plugin.policy.judge.decide_async.assert_awaited_once()
        self.send.assert_awaited_once()
        self.assertEqual(len(self.plugin._workspace(e).data["checks"]), 1)
        self.assertEqual(len((self.root/gate.DECISIONS_FILE).read_text("utf8").splitlines()), 1)
        self.assertIn("输入 23 tok", self.plugin._usage_report())

    async def test_decorate_once(self):
        e = message()
        await self.turn(e)
        e.set_result(e.plain_result("已检查"))
        await self.plugin.mark_aux_reply(e)
        await self.plugin.mark_aux_reply(e)
        self.assertEqual(e.get_result().chain[-1].text, "已检查 🐉")
        self.assertTrue(self.plugin.policy.session(e.unified_msg_origin).last_trace["stamped"])

    async def test_webchat(self):
        e = message(platform="webchat")
        await self.turn(e)
        self.assertIsNone(e.get_extra("enable_streaming"))

    async def test_failed_call(self):
        self.resp.completion_text = "{}"
        e = message()
        req = await self.turn(e)
        self.assertFalse(req.extra_user_content_parts)
        self.assertFalse(e.get_extra(main.AUX_FLAG))
        self.assertFalse(self.plugin._workspace(e).data)
        self.assertLessEqual(self.plugin.policy.session(e.unified_msg_origin).cooling, 3)
        bill = store.read_json(self.root/"usage.json", {})
        self.assertEqual((bill["fail"], bill["output"]), (1, 8))
        next_event = message()
        await self.turn(next_event)
        self.assertIsNone(next_event.get_extra("enable_streaming"))
        self.send.assert_awaited_once()

    async def test_cooldown_zero(self):
        self.plugin = self.make(cooldown=0)
        await self.turn(message())
        await self.turn(message())
        self.assertEqual(self.send.await_count, 2)

    async def test_cooldown_force(self):
        await self.turn(message())
        await self.turn(message())
        await self.turn(message("问问GPT，看看代码"))
        self.assertEqual(self.send.await_count, 2)
        self.plugin.policy.judge.decide_async.assert_awaited_once()

    async def test_concurrent_same_session(self):
        entered, release = asyncio.Event(), asyncio.Event()
        async def hold(**_):
            entered.set()
            await release.wait()
            return self.resp
        self.send.side_effect = hold
        first = asyncio.create_task(self.turn(message()))
        await asyncio.wait_for(entered.wait(), 1)
        try:
            self.assertIn("正在处理", await self.command("完成"))
            self.assertIn("正在处理", await self.command("记 进度 写入"))
            req = await self.turn(message())
            self.assertFalse(req.extra_user_content_parts)
            self.send.assert_awaited_once()
        finally:
            release.set()
            await first

    async def test_sessions_independent(self):
        await asyncio.gather(*(self.turn(message("帮我查插件"+str(i), sid=str(i))) for i in range(10)))
        self.assertEqual(self.send.await_count, 10)
        self.assertEqual(store.read_json(self.root/"usage.json", {})["calls"], 10)
        self.assertEqual(len(list((self.root/"tasks").glob("*.json"))), 10)

    async def test_admin_only(self):
        for cmd in ("复盘","忘","学 任务 测试","改 1","采纳 1","对比","用量","校准"):
            self.assertIn("管理员", await self.command(cmd, admin=False))
            self.assertIn("管理员", await self.command(cmd, group=True))
        self.send.assert_not_awaited()

    async def test_review(self):
        self.plugin = self.make(review_enabled=True)
        await self.turn(message("接着处理这一项"))
        self.assertIn("1.", await self.command("复盘"))
        self.assertIn("CHAT", await self.command("改 1"))
        self.assertIn("已处理", await self.command("采纳 1"))
        self.assertFalse(gate.check_learned(self.root, "接着处理这一项"))
        self.assertIn("判断", await self.command("改个插件"))
        self.assertEqual(self.send.await_count, 2)

    async def test_teach_forget(self):
        self.assertIn("任务 1 条", await self.command("学 任务 特定说法"))
        await self.command("忘")
        self.assertTrue(gate.check_learned(self.root, "特定说法"))
        await self.command("确认清空学习")
        self.assertIsNone(gate.check_learned(self.root, "特定说法"))

    async def test_close_only_once(self):
        await self.command("修复插件")
        for field in ("进度","文件","验证","待办","决策"):
            self.assertIn("已记录", await self.command(f"记 {field} 测试{field}"))
        self.assertIn("测试进度", await self.command("状态"))
        self.assertIn("收尾归档", await self.command("完成"))
        self.assertIn("不用收尾", await self.command("完成"))
        self.assertIn("没有", await self.command("状态"))
        self.assertEqual(self.send.await_count, 2)
        self.assertEqual(len(list((self.root/"archive").glob("*.json"))), 1)
        self.memory.add_memory.assert_not_awaited()

    async def test_no_auto_commands(self):
        for text in ("/gpt 复盘", "gpt 忘", "GPT 状态"):
            await self.turn(message(text))
        self.send.assert_not_awaited()

    async def test_declined_blocks_tool(self):
        e = message("不要问 GPT 帮我写代码")
        await self.turn(e)
        output = [r async for r in self.plugin.ask_gpt(e, "改程序")]
        self.assertIn("不允许", output[0])
        self.send.assert_not_awaited()

    async def test_no_global_history(self):
        archive = self.root / "archive"
        archive.mkdir(parents=True)
        (archive/"tasks.md").write_text("另一个群的内容", encoding="utf-8")
        self.plugin = self.make(memory_recall=True,share_last_task=True)
        e = message()
        req = ProviderRequest(prompt=e.message_str, contexts=[{"role":"user","content":"旧对话"}])
        await self.plugin.on_req(e,req)
        self.memory.search_memories.assert_awaited_once()
        self.assertEqual(self.memory.search_memories.await_args.kwargs["session_id"],e.unified_msg_origin)
        card = self.send.await_args.kwargs["prompt"]
        for token in ("另一个群的内容","旧对话","last_task","long_memory"):
            self.assertNotIn(token,card)

    async def test_history_roles(self):
        self.plugin = self.make(share_history=True)
        for group in (True, False):
            e = message(group=group, wake=True)
            req = ProviderRequest(prompt=e.message_str, contexts=[
                {"role":"system","content":"系统信息"}, {"role":"tool","content":"工具信息"},
                {"role":"user","content":[{"type":"text","text":"旧对话"},{"type":"text","text":"其他附加"}]},
            ])
            await self.plugin.on_req(e,req)
            card = self.send.await_args.kwargs["prompt"]
            for token in ("系统信息","工具信息","其他附加"):
                self.assertNotIn(token, card)
            self.assertEqual("旧对话" in card, not group)

    async def test_no_foreign_memory_row(self):
        self.plugin = self.make(memory_recall=True)
        self.memory.search_memories.return_value = [SimpleNamespace(session_id="other", content="其他会话")]
        await self.turn(message())
        self.assertNotIn("其他会话",self.send.await_args.kwargs["prompt"])

    async def test_redact_forwarding(self):
        self.plugin = self.make(log_gate_text=True, review_enabled=True)
        e = message("帮我改插件 api_key=FAKE_VALUE Bearer FAKE_VALUE")
        req = await self.turn(e)
        self.assertIn("FAKE_VALUE", req.prompt)
        self.assertNotIn("FAKE_VALUE", str(self.send.await_args))
        self.assertNotIn("FAKE_VALUE", str(self.plugin.policy.judge.decide_async.await_args))
        for path in self.root.rglob("*.json*"):
            self.assertNotIn("FAKE_VALUE", path.read_text("utf8"))

    async def test_nonprivate_missing_group_is_unknown(self):
        e = message(group=True)
        e.message_obj.group = None
        self.assertFalse(self.plugin._allow_here(e))

    async def test_report_and_stats_reload(self):
        await self.turn(message())
        self.plugin = self.make()
        self.assertIn("一致 1 次", await self.command("对比"))
        self.assertIn("缺少独立人工标注集", await self.command("校准"))
        self.assertIn("成功 1", await self.command("用量"))

    async def test_project_resume_and_reload(self):
        self.assertIn("当前项目", await self.command("项目 双脑"))
        await self.command("记 进度 适配器已完成")
        await self.command("记 决策 使用单一主脑")
        await self.command("记 文件 gate.py")
        first = self.plugin._workspace(message()).task_id
        self.assertIn("已在本地挂起", await self.command("挂起"))
        self.plugin = self.make()
        self.assertIn("双脑", await self.command("项目"))
        result = await self.command("继续 双脑")
        self.assertIn("适配器已完成", result)
        self.assertIn("使用单一主脑", result)
        self.assertIn("gate.py", result)
        self.assertNotEqual(self.plugin._workspace(message()).task_id, first)
        self.send.assert_not_awaited()

    async def test_project_isolation(self):
        await self.command("项目 测试甲")
        await self.command("记 进度 甲的私人记录")
        await self.command("挂起")
        self.assertNotIn("测试甲", await self.command("项目",group=True))
        self.assertNotIn("测试甲", self.plugin._workspace(message(sid="zz")).projects)
        await self.command("项目 测试乙")
        self.assertIn("尚未收尾", await self.command("继续 测试甲"))
        self.assertNotIn("甲的私人记录", await self.command("状态"))
        self.plugin.cfg["share_last_task"]=True
        req = await self.turn(message("帮我改插件"))
        self.assertNotIn("甲的私人记录",str(self.send.await_args))
        self.assertNotIn("甲的私人记录",str(req.extra_user_content_parts))
        self.assertIn("测试乙",str(req.extra_user_content_parts))

    async def test_project_stale(self):
        await self.command("项目 长期")
        await self.command("记 待办 打包")
        ws = self.plugin._workspace(message())
        ws.data["touched"] -= store.STALE_SECONDS + 2
        ws.save()
        self.assertIn("没有",await self.command("状态"))
        self.assertIn("打包",await self.command("继续"))
        self.send.assert_not_awaited()

    async def test_project_no_overwrite(self):
        await self.command("项目 工程")
        await self.command("记 决策 固定方案")
        self.assertIn("已有活动项目",await self.command("项目 重命名"))
        await self.command("挂起")
        self.assertIn("已存在",await self.command("项目 工程"))
        self.assertIn("固定方案",await self.command("继续"))
        self.send.assert_not_awaited()

    async def test_named_project_done(self):
        await self.command("项目 脚本")
        self.assertIn("收尾归档",await self.command("完成"))
        self.assertIn("已恢复项目",await self.command("继续 脚本"))
        self.assertEqual(self.plugin._workspace(message()).data["decisions"],[])
        self.send.assert_awaited_once()

    async def test_admin_feedback_and_diagnosis(self):
        e = message("接下来请帮我分析")
        await self.turn(e)
        self.assertIn("管理员",await self.command("刚才那句是闲聊",admin=False))
        self.assertIn("管理员",await self.command("诊断",group=True))
        self.assertIn("判官",await self.command("诊断"))
        self.assertIn("闲聊 1 条",await self.command("刚才那句是闲聊"))
        self.assertFalse(gate.check_learned(self.root,e.message_str))
        self.send.assert_awaited_once()

    async def test_metadata_scope(self):
        self.plugin = self.make(memory_recall=True)
        e = message()
        self.memory.search_memories.return_value = [
            SimpleNamespace(metadata={"session_id":e.unified_msg_origin},content="我的资料"),
            SimpleNamespace(metadata={"session_id":"other"},content="别处的资料"),
            SimpleNamespace(content="未知来源"),
        ]
        r = await self.plugin._recall(e,"插件")
        self.assertEqual(r,"我的资料")

    async def test_project_respects_cooldown(self):
        await self.command("项目 部署")
        await self.command("记 进度 迁移完成")
        await self.turn(message())
        req=await self.turn(message("接着上次的部署"))
        self.assertIn("迁移完成",str(req.extra_user_content_parts))
        self.send.assert_awaited_once()

    async def test_suspend_existing(self):
        await self.command("帮我查查程序")
        self.assertIn("已在本地挂起", await self.command("挂起 维护"))
        self.assertIn("帮我查查程序",await self.command("继续 维护"))
        self.send.assert_awaited_once()
