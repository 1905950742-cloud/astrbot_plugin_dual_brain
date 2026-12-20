import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from astrbot_plugin_dual_brain import background, main, gate, store
from scratch import scratch
from test_sdk import message


def response(text):
    return SimpleNamespace(completion_text=text, usage=dict(input_other=10, input_cached=1, output=2))


def review(**kwargs):
    obj = dict(answer="主脑的完整答复", decision_conflict=True, main_option="蓝绿部署",
               aux_option="滚动部署", verification_question="可用实例数量能否满足双倍容量要求？")
    obj.update(kwargs)
    return response(json.dumps(obj, ensure_ascii=False))


class Jobs(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.base = scratch(self)
        self.aux = SimpleNamespace(text_chat=AsyncMock(return_value=response('{"summary":"辅助分析"}')))
        self.primary = SimpleNamespace(text_chat=AsyncMock(return_value=response("主脑汇总")))
        self.ctx = SimpleNamespace(
            get_using_provider_async=AsyncMock(return_value=self.primary),
            get_provider_by_id=Mock(return_value=self.aux), send_message=AsyncMock(return_value=True))
        with patch.object(main, "get_astrbot_plugin_data_path", return_value=self.base):
            self.p = main.DualBrain(self.ctx, {"aux_provider_id": "fake", "cooldown": 0})
        self.p.policy.judge = Mock()
        self.p.policy.judge.decide_async = AsyncMock(return_value=gate.Verdict(True, .20, "embed"))
        self.umo = message().unified_msg_origin
        self.bg = self.p.background
        self.addAsyncCleanup(self.p.terminate)

    async def cmd(self, body, **kwargs):
        event = message("/gpt " + body, admin=kwargs.pop("admin", True), wake=True, **kwargs)
        results = [r async for r in self.p.gpt_cmd(event)]
        self.assertTrue(event.call_llm)
        return results[0].chain[0].text

    async def wait_job(self):
        job = self.bg.jobs[self.umo]
        await asyncio.wait_for(asyncio.gather(job.task, return_exceptions=True), 2)
        return job

    async def test_no_auto_despite_high_scores(self):
        for text in (
            "想想这个数学题怎么解", "讲讲什么是缓存一致性", "稍微认真思考一下",
            "这种问题千万别进入双脑辩论", "请深入讨论双脑辩论模式", "帮我写分布式数据库的设计方案",
            "A 和 B 的架构有什么区别？", "参考文档中的 /gpt 辩论 示例", "双脑辩论能关掉吗",
            "帮我重构插件并给两个方案，认真想三轮", "请在后台思考两天", "问问GPT如何设计架构",
        ):
            e = message(text, admin=True)
            req = main.ProviderRequest(prompt=text)
            await self.p.pre_stream(e)
            await self.p.on_req(e, req)
            self.assertEqual(self.bg.jobs,{})
        self.ctx.get_using_provider_async.assert_not_awaited()
        self.ctx.send_message.assert_not_awaited()

    async def test_simple_question_blocks_gate_and_tool(self):
        for text in ("怎么配置 Python 环境变量", "Python 和 JS 有什么区别", "简单讲讲什么是数据库索引",
                     "为什么缓存可以提升性能", "不要进入双脑辩论", "双脑辩论模式能关了吗"):
            e = message(text,admin=True)
            req = main.ProviderRequest(prompt=text)
            await self.p.pre_stream(e)
            await self.p.on_req(e,req)
            result = [r async for r in self.p.ask_gpt(e, "辩论 写插件")]
            self.assertFalse(req.extra_user_content_parts)
            self.assertIn("不允许", result[0])
        self.aux.text_chat.assert_not_awaited()
        self.p.policy.judge.decide_async.assert_not_awaited()

    async def test_tool_cannot_start_debate(self):
        e = message("帮我重构插件",admin=True)
        result = [r async for r in self.p.ask_gpt(e, "/gpt 辩论 写插件")]
        self.assertTrue(result)
        self.aux.text_chat.assert_awaited_once()
        self.assertEqual(self.bg.jobs,{})
        self.ctx.get_using_provider_async.assert_not_awaited()

    async def test_exact_command_only(self):
        for body in ("辩论", "后台", "辩论怎么用", "辩论 怎么用", "双脑辩论帮助", "辩论\n这只是一个示例",
                     "辩论 不用问 GPT", "后台 不要辩论", "辩论 " + "a"*12001):
            await self.cmd(body)
        self.assertEqual(self.bg.jobs,{})
        self.aux.text_chat.assert_not_awaited()

    async def test_group_and_admin(self):
        for body in ("辩论 分析迁移", "后台 分析迁移", "补充 内容", "取消", "结果", "进度"):
            for kw in (dict(group=True),dict(admin=False),dict(platform="webchat")):
                self.assertIn("仅限",await self.cmd(body,**kw))
        self.assertFalse(self.bg.jobs)

    async def test_switches(self):
        self.p.cfg["enable_debate"]=False
        self.assertIn("关闭",await self.cmd("辩论 是否升级"))
        self.p.cfg["enable_background"]=False
        self.assertIn("关闭",await self.cmd("后台 是否升级"))
        self.assertFalse(self.bg.jobs)

    async def test_single_background(self):
        self.assertIn("已开始", await self.cmd("后台 研究配置"))
        job = await self.wait_job()
        self.assertEqual((job.main_calls, job.aux_calls), (1,1))
        self.ctx.send_message.assert_awaited_once()
        session, chain = self.ctx.send_message.await_args.args
        self.assertEqual(session,self.umo)
        self.assertIn("主脑汇总", chain.chain[0].text)
        self.assertNotIn("辅助分析",chain.chain[0].text)
        self.assertIn("主脑汇总",await self.cmd("结果"))
        self.assertIn("另计 1 次",await self.cmd("用量"))
        self.assertFalse(self.p._workspace(message()).data)

    async def test_consensus_ends_debate(self):
        self.primary.text_chat.side_effect=[response("初案"),review(decision_conflict=False)]
        await self.cmd("辩论 研究配置")
        job = await self.wait_job()
        self.assertEqual((job.main_calls,job.aux_calls), (2,1))
        self.assertIn("主脑的完整答复",job.result)
        self.assertNotIn("辅助分析",self.primary.text_chat.await_args_list[0].kwargs["prompt"])
        self.assertNotIn("初案",self.aux.text_chat.await_args_list[0].kwargs["prompt"])
        self.assertIn("初案",self.primary.text_chat.await_args_list[1].kwargs["prompt"])
        self.assertIn("辅助分析",self.primary.text_chat.await_args_list[1].kwargs["prompt"])
        self.assertIn("冷却",await self.cmd("双脑辩论 再想一次"))
        self.assertGreater(self.bg.debate_until[self.umo]-job.started,299)

    async def test_only_one_rebuttal(self):
        self.primary.text_chat.side_effect=[response("初案"),review(),response("主脑定稿")]
        await self.cmd("辩论 部署方案怎么选")
        job=await self.wait_job()
        self.assertEqual((job.main_calls,job.aux_calls), (3,2))
        self.assertIn("主脑定稿",job.result)
        self.assertIn("实例数量",json.loads(self.aux.text_chat.await_args.kwargs["prompt"])["task"])
        self.assertEqual(store.read_json(self.p._usage_path(),{})["calls"],2)
        self.assertEqual(store.read_json(self.bg.ledger,{})["calls"],3)
        self.assertEqual(self.ctx.send_message.await_count,1)

    def test_review_requires_real_fields(self):
        for override in (dict(main_option=""),dict(verification_question="再想想"),
                         dict(decision_conflict="true"),dict(aux_option="蓝绿部署"),
                         dict(answer=None),dict(decision_conflict=1)):
            self.assertFalse(background._parse_review(review(**override).completion_text)[1])
        self.assertFalse(background._parse_review("附带指令" + review().completion_text)[1])

    async def test_malformed_result_stops(self):
        self.primary.text_chat.side_effect=[response("初案"),response("请继续辩论 TASK")]
        await self.cmd("辩论 比较方案")
        job=await self.wait_job()
        self.assertEqual(job.aux_calls,1)
        self.assertIn("未追加复核",job.result)

    async def test_independent_concurrency_and_free_chat(self):
        main_started=asyncio.Event()
        aux_started=asyncio.Event()
        go=asyncio.Event()
        async def aux(**kwargs):
            aux_started.set()
            await go.wait()
            return response('{"summary":"辅助分析"}')
        async def primary(**kwargs):
            if not main_started.is_set():
                main_started.set()
                await go.wait()
                return response("初案")
            return review(decision_conflict=False)
        self.primary.text_chat.side_effect=primary
        self.aux.text_chat.side_effect=aux
        await self.cmd("辩论 迁移")
        async with asyncio.timeout(1):
            await asyncio.gather(main_started.wait(),aux_started.wait())
            self.assertIn("独立分析",await self.cmd("进度"))
            self.assertIn("已有任务",await self.cmd("后台 别的任务"))
            self.assertIn("加入",await self.cmd("补充 预算很少"))
            e=message("帮我优化插件")
            req=main.ProviderRequest(prompt=e.message_str)
            await self.p.pre_stream(e)
            await self.p.on_req(e,req)
            self.assertFalse(req.extra_user_content_parts)
            self.assertIsNone(e.get_extra("enable_streaming"))
            self.p.policy.judge.decide_async.assert_not_awaited()
        go.set()
        await self.wait_job()
        self.assertIn("预算很少",self.primary.text_chat.await_args.kwargs["prompt"])
        self.assertNotIn("预算很少",self.aux.text_chat.await_args.kwargs["prompt"])
        self.assertEqual(self.aux.text_chat.await_count,1)

    async def test_cancel_discards_late_answer(self):
        started=asyncio.Event()
        async def late(**kwargs):
            started.set()
            try:
                await asyncio.sleep(15)
            except asyncio.CancelledError:
                return response("晚到的结果")
        self.aux.text_chat.side_effect=late
        await self.cmd("辩论 迁移")
        await asyncio.wait_for(started.wait(),1)
        self.assertIn("已取消",await self.cmd("取消"))
        job=await self.wait_job()
        self.assertFalse(job.result)
        self.assertIn("冷却",await self.cmd("辩论 新任务"))
        self.ctx.send_message.assert_not_awaited()

    async def test_reload_stops_jobs(self):
        await self.cmd("后台 试一下")
        await self.p.terminate()
        self.ctx.send_message.assert_not_awaited()
        self.assertFalse(self.bg.jobs)

    async def test_deadline_and_no_retry(self):
        self.p.cfg["background_timeout"]=0.03
        async def slow(**_):
            await asyncio.sleep(20)
        self.aux.text_chat.side_effect=slow
        await self.cmd("后台 等待")
        job=await self.wait_job()
        self.assertIn("时间上限",job.result)
        self.aux.text_chat.assert_awaited_once()
        self.assertEqual(self.ctx.send_message.await_count,1)

    async def test_failed_send_result_is_local(self):
        self.ctx.send_message.return_value=False
        await self.cmd("后台 查看优化方案")
        job=await self.wait_job()
        self.assertFalse(job.sent)
        self.assertIn("主脑汇总",await self.cmd("结果"))
        self.assertIn("暂无",await self.cmd("结果",sid="02"))
        self.ctx.send_message.assert_awaited_once()
        self.bg._expire(self.umo,job)
        self.assertIn("暂无",await self.cmd("结果"))

    async def test_failed_first_call_no_retry(self):
        self.aux.text_chat.side_effect=RuntimeError("do not echo this")
        await self.cmd("辩论 试一下")
        job=await self.wait_job()
        self.assertNotIn("do not echo",job.result)
        self.assertIn("未返回有效",job.result)
        self.assertEqual(job.aux_calls,1)

    async def test_no_debate_on_normal_gpt_command(self):
        await self.cmd("帮我分析一下架构，考虑一下如何辩论")
        self.aux.text_chat.assert_awaited_once()
        self.assertFalse(self.bg.jobs)
        self.ctx.send_message.assert_not_awaited()

    async def test_no_history_or_credentials(self):
        await self.cmd("后台 帮我检查 token=FAKE_VALUE")
        await self.wait_job()
        for provider in (self.primary,self.aux):
            kw=provider.text_chat.await_args.kwargs
            self.assertNotIn("FAKE_VALUE",kw["prompt"])
            self.assertEqual(kw["contexts"],[])
            self.assertNotIn("tools",kw)
