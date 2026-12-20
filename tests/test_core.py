import asyncio
import json
from scratch import scratch
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from astrbot_plugin_dual_brain import brain, gate, router, store
from astrbot_plugin_dual_brain.evaluate import metrics, report
from astrbot_plugin_dual_brain.policy import Policy, SCHEMA, settings
from migrate_task import migrate


class Core(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = scratch(self)

    def policy(self, **cfg):
        policy = Policy(settings(cfg), self.root, lambda _: None)
        policy.judge = Mock()
        policy.judge.decide_async = AsyncMock(return_value=gate.Verdict(True, 0.06, "hybrid-llm"))
        return policy

    def test_defaults(self):
        self.assertEqual(settings(None), {k: v["default"] for k, v in SCHEMA.items()})
        cfg = settings({"cooldown": 0, "enable_auto": "false", "gate_threshold": float("nan")})
        self.assertEqual(cfg["cooldown"], 0)
        self.assertFalse(cfg["enable_auto"])
        self.assertEqual(cfg["gate_threshold"], 0.08)
        self.assertEqual(cfg["min_chars"], 240)

    def test_force(self):
        for raw in ("问问Gpt，接口", "让GPT看看接口", "叫辅助脑分析接口", "/GPT 接口", "@GPT 接口"):
            self.assertTrue(router.is_force(raw))
            self.assertEqual(router.strip_force(raw), "接口")
        for raw in ("别问问GPT帮我写代码", "不用调用 GPT 排查插件", "不要问GPT"):
            self.assertEqual(router.decide(raw), (False, "declined"))

    def test_rules(self):
        self.assertTrue(router.decide("请调试水族箱", keywords=["水族箱"])[0])
        self.assertFalse(router.decide("帮我查一下 capital")[0])
        self.assertFalse(router.decide("https://example.com")[0])
        self.assertTrue(router.decide("好烦，帮我修这个插件")[0])
        self.assertFalse(router.is_exit("为什么进程结束了"))
        self.assertFalse(router.decide("今天好累想抱抱")[0])

    async def test_no_gate_for_hard_stops(self):
        p = self.policy()
        p.session("a").switch(60)
        for text in ("今天好累","好的","抱抱","不用问 GPT 看接口","先这样"):
            self.assertFalse((await p.decide(text, "a"))[0])
        self.assertFalse(p.session("a").until)
        p.cfg["enable_auto"] = False
        self.assertFalse((await p.decide("帮我改插件", "a"))[0])
        self.assertTrue((await p.decide("问问 GPT，报错", "a"))[0])
        p.judge.decide_async.assert_not_awaited()

    async def test_no_gate_long_chat(self):
        p = self.policy(enable_gate=False)
        await p.decide("改一下代码", "a")
        self.assertFalse((await p.decide("我昨天去花园看到了好多不同颜色的花", "a"))[0])
        self.assertTrue((await p.decide("请按照上面的步骤继续排查一下", "a"))[0])
        p.judge.decide_async.assert_not_awaited()

    async def test_single_gate_and_private_log(self):
        p = self.policy()
        self.assertTrue((await p.decide("接着处理这一项", "a"))[0])
        p.judge.decide_async.assert_awaited_once()
        data = (self.root/gate.DECISIONS_FILE).read_text("utf8").splitlines()
        self.assertEqual(len(data), 1)
        self.assertNotIn("text", json.loads(data[0]))
        self.assertTrue(p.session("a").until)
        self.assertFalse(p.session("b").until)
        self.assertEqual(store.read_json(self.root/"stats.json", {})["flip"], 1)
        self.assertEqual(p.reviews(), [])

    async def test_consecutive_disagreements(self):
        p = self.policy(verify_flip=2, switch_min_chars=3)
        for message, expected in (("查查这个",False), ("帮我改插件",True), ("再来一次",False), ("重来一次",True)):
            self.assertEqual((await p.decide(message, "a"))[0], expected)
        self.assertEqual(p.session("a").streak, 0)

    async def test_direction_change(self):
        p = self.policy(verify_flip=2, switch_min_chars=3)
        await p.decide("试一试","a")
        p.judge.decide_async.return_value = gate.Verdict(False, 0, "embed")
        self.assertTrue((await p.decide("查一下插件", "a"))[0])
        self.assertFalse((await p.decide("部署环境变量", "a"))[0])

    async def test_veto_does_not_open_task(self):
        p = self.policy()
        p.judge.decide_async.return_value = gate.Verdict(False, -0.02, "hybrid")
        self.assertFalse((await p.decide("改下脚本", "a"))[0])
        self.assertFalse(p.session("a").until)

    async def test_teaching_overrides_rules_but_not_explicit_refusal(self):
        p = self.policy(verify_mode="maintain")
        gate.learn(self.root, "帮我改插件", False)
        gate.learn(self.root, "走起", True)
        gate.learn(self.root, "别问 GPT", True)
        for text, expected in (("帮我改插件", False), ("走起", True), ("别问 GPT", False)):
            self.assertEqual((await p.decide(text, "a"))[0], expected)
        p.judge.decide_async.assert_not_awaited()

    async def test_error_fallback_and_backoff(self):
        p = self.policy()
        p.judge.decide_async.side_effect = TimeoutError
        self.assertTrue((await p.decide("改一下插件", "a"))[0])
        self.assertFalse((await p.decide("别的事情你可不可以也帮忙看看呢", "a"))[0])
        p.judge.decide_async.assert_awaited_once()

    async def test_short_followup(self):
        p = self.policy(switch_min_chars=12)
        p.session("a").switch(100)
        self.assertFalse((await p.decide("接着说", "a"))[0])
        p.judge.decide_async.assert_not_awaited()

    async def test_mode_off_still_recovers_uncertain(self):
        p = self.policy(verify_mode="off")
        self.assertTrue((await p.decide("重新来一下", "a"))[0])
        self.assertFalse((self.root/"stats.json").exists())
        self.assertTrue((await p.decide("帮我改插件", "a"))[0])
        p.judge.decide_async.assert_awaited_once()

    async def test_learn_transfers_label(self):
        text = "这句话到底算什么"
        gate.learn(self.root, text)
        gate.learn(self.root, text, False)
        self.assertFalse(gate.check_learned(self.root, text))
        self.assertEqual(gate.load_learned(self.root)["task"], [])
        p = self.policy()
        self.assertFalse((await p.decide(text, "a"))[0])
        p.judge.decide_async.assert_not_awaited()
        gate.forget(self.root)
        self.assertIsNone(gate.check_learned(self.root, text))

    def test_learn_no_prefix_match(self):
        gate.learn(self.root, "长" * 150 + "原文")
        self.assertIsNone(gate.check_learned(self.root, "长" * 150 + "另一件事"))

    def test_review_stable_ids(self):
        p = self.policy()
        data = [dict(text=str(i), status="pending", judge=True, state=False) for i in range(12)]
        store.write_json(self.root/"verify_review.json", data)
        first = p.reviews()[-8]
        self.assertEqual(first["id"], 5)
        p.mark(5, True)
        p.mark(6, False)
        self.assertIsNone(p.mark(5, False))
        self.assertTrue(gate.check_learned(self.root, "4"))
        self.assertFalse(gate.check_learned(self.root, "5"))
        self.assertEqual(p.judge.refresh.call_count, 2)

    async def test_hybrid_boundaries(self):
        model = SimpleNamespace(text_chat=AsyncMock(return_value=SimpleNamespace(completion_text="TASK")))
        embed = Mock()
        h = gate.HybridGate(embed, gate.LLMGate(model), 0.06)
        for score, value in ((-0.1, False), (0.02, False), (0.08, True), (0.14, True), (0.2, True)):
            embed.score.return_value = score
            self.assertEqual((await h.decide_async("测试")).need, value)
        model.text_chat.assert_awaited_once()

    async def test_invalid_llm_answer(self):
        model = SimpleNamespace(text_chat=AsyncMock(return_value=SimpleNamespace(completion_text="NOT A TASK")))
        self.assertIsNone((await gate.LLMGate(model).decide_async("x")).need)

    async def test_hybrid_embed_outage_no_paid_fallback(self):
        h = gate.HybridGate(Mock(), Mock())
        h.embed.score.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            await h.decide_async("x")
        h.llm.decide_async.assert_not_called()

    async def test_embeddings_once_per_model(self):
        vector = gate.EmbedGate(self.root)
        def fake(texts):
            return [[1., 0.] if text not in gate.SEED_CHAT else [0., 1.] for text in texts]
        with patch.object(gate.EmbedGate, "_embed", side_effect=fake) as embed:
            await asyncio.gather(*(asyncio.to_thread(vector.ready) for _ in range(10)))
            self.assertEqual(embed.call_count, 1)
            gate.EmbedGate(self.root).ready()
            self.assertEqual(embed.call_count, 1)
            gate.EmbedGate(self.root, model="other").ready()
            self.assertEqual(embed.call_count, 2)

    def test_vector_shape_validation(self):
        for vec in ([], [0.0], [float("nan")]):
            with self.assertRaises(ValueError):
                gate._norm(vec)
        with self.assertRaises(ValueError):
            gate._cos([1, 0], [1])

    def test_full_json_before_limit(self):
        raw = json.dumps(dict(findings=["x" * 10000], opinion_level="CRITICAL", confidence="high"))
        result = brain.normalize(raw, max_chars=200)
        self.assertEqual(result["opinion_level"], "CRITICAL")
        self.assertLessEqual(len(brain.render(result, max_chars=200)), 200)
        self.assertTrue(brain.substantial(brain.normalize('{"needs":["日志"]}')))

    def test_empty_and_plain(self):
        for raw in ("", "{}", "[]", '{"findings":[null, 1, " "]}'):
            self.assertFalse(brain.normalize(raw)["ok"])
        self.assertEqual(brain.normalize("普通文本")["findings"], ["普通文本"])

    async def test_failure_elapsed_and_redaction(self):
        async def fail(**_):
            await asyncio.sleep(.02)
            raise RuntimeError("internal detail")
        r = await brain.consult(SimpleNamespace(text_chat=fail), task="abc")
        self.assertFalse(r["ok"])
        self.assertGreater(r["elapsed"], 0)
        self.assertNotIn("internal detail", str(r))
        r = await brain.consult(SimpleNamespace(text_chat=fail), task="abc", timeout=.01)
        self.assertIn("超时", str(r))

    def test_stale_and_done_once(self):
        now = [123]
        w = store.Workspace(self.root, "a", lambda: now[0])
        task_id = w.ensure("先前目标")
        now[0] += store.STALE_SECONDS
        self.assertEqual(w.maybe_archive()["task_id"], task_id)
        self.assertIsNone(w.finish())
        self.assertEqual(w.summary(), "")
        self.assertNotEqual(w.ensure("新目标"), task_id)
        self.assertEqual(len(list((self.root/"archive").glob("*.json"))), 1)

    def test_archive_failure_preserves_active(self):
        w = store.Workspace(self.root, "a")
        w.ensure("先前目标")
        with patch.object(store, "write_json", side_effect=OSError):
            with self.assertRaises(OSError):
                w.finish()
        self.assertTrue(store.Workspace(self.root, "a").active)

    def test_legacy_migration(self):
        (self.root/"tasks").mkdir()
        path = self.root/"tasks"/"A_B.json"
        store.write_json(path, dict(task_id="T12345678", goal="test", status=store.STATUS_ACTIVE,
                                    touched=100))
        original = path.read_bytes()
        migrate(self.root, "A:B")
        self.assertFalse(store.Workspace(self.root, "A:B").data)
        migrate(self.root, "A:B", True)
        self.assertEqual(store.Workspace(self.root, "A:B").task_id, "T12345678")
        with self.assertRaises(FileExistsError):
            migrate(self.root, "A:B", True)
        self.assertFalse(store.Workspace(self.root, "A?B").data)
        self.assertEqual(original, path.read_bytes())

    def test_task_corruption_preserved(self):
        w = store.Workspace(self.root, "xx")
        w.start("x")
        w.path.write_text("invalid", encoding="utf-8")
        with self.assertRaises(ValueError):
            store.Workspace(self.root, "xx")
        self.assertEqual(w.path.read_text(), "invalid")

    def test_evaluation_no_self_labels(self):
        data = '{"backend":"hybrid-llm","verdict":"TASK","score":0.07}\n{"backend":"verify","score":1}\ninvalid\n'
        (self.root/gate.DECISIONS_FILE).write_text(data, encoding="utf-8")
        r = report(self.root)
        self.assertIn("灰区 1/1", r)
        self.assertIn("排除 2 行", r)
        self.assertIn("缺少独立人工标注集", r)
        self.assertNotIn("候选阈值", r)

    def test_evaluation_human_gold(self):
        pairs = [(0.01, False), (0.07, True)]*10
        self.assertEqual(metrics(pairs, 0.08)["fn"], 10)
        path = self.root/"gold.jsonl"
        path.write_text("".join(json.dumps(dict(score=s, label="TASK" if label else "CHAT"))+"\n"
                                for s, label in pairs), encoding="utf8")
        self.assertIn("候选阈值 +0.070000", report(self.root, gold=path))

    def test_session_limit(self):
        p = self.policy()
        for i in range(4000):
            p.session(str(i))
        self.assertEqual(len(p.sessions), 512)
