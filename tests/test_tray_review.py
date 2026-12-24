from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from advisor.combat_calibration import default_calibration_path, load_calibration_model
from advisor.run_history import load_run
from realtime.controller import PystrayTrayBackend
from realtime.installation import DiscoveryResult
from realtime.post_run_review import (
    BUSY_MESSAGE,
    ERROR_MESSAGE,
    NO_REVIEWABLE_RUN_MESSAGE,
    NO_RUNS_MESSAGE,
    PostRunReviewAction,
    find_latest_run_file,
    generate_and_open_latest_review,
    list_recent_run_files,
    review_output_path,
)
from realtime.public_beta import build_public_beta_controller
from review import html_report
from review.engine import Engine
from review.run_review import RunReview, review_file
from storage.release_database import build_release_database

ROOT = Path(__file__).resolve().parents[1]
DEV_RUN_SHOP = ROOT / "coach" / "eval" / "runs" / "dev" / "1773034032.run"
# The campfire policy recommends healing at both rests. The player healed at
# F16 and upgraded at F32, which is a Tier-2 disagreement.
DEV_RUN_SHOP_DISAGREEMENTS = (
    ("1", "F14-card"),
    ("1", "F08-card"),
    ("1", "F12-card"),
    ("1", "F06-card"),
    ("2", "F02-card"),
    ("2", "F32-rest"),
)
DISAGREEMENT_CARD = re.compile(
    r'<article class="decision-card card-tier([12])" id="decision-([^"]+)"'
)
DEV_RUN_ONE_CARD = ROOT / "coach" / "eval" / "runs" / "dev" / "1773317604.run"
DEV_RUN_WIN = ROOT / "coach" / "eval" / "runs" / "dev" / "1772816067.run"
UNSCORED_SHOP_RUN = ROOT / "coach" / "eval" / "runs" / "test" / "1791474137.run"
COLLECTED_ROOT = ROOT / "build" / "collected-runs"
STEAM_ID = "76561198000000042"


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_fake_pystray():
    module = types.ModuleType("pystray")

    class FakeMenuItem:
        def __init__(
            self,
            text,
            action,
            checked=None,
            radio=False,
            default=False,
            visible=True,
            enabled=True,
        ):
            self.text = text
            self.action = action
            self.visible = visible
            self.enabled = enabled

        def resolve_text(self) -> str:
            return self.text(self) if callable(self.text) else str(self.text)

        def is_visible(self) -> bool:
            return bool(self.visible(self)) if callable(self.visible) else bool(self.visible)

    class FakeMenu:
        SEPARATOR = object()

        def __init__(self, *items):
            self.items = list(items)

    class FakeIcon:
        def __init__(self, name, icon, title, menu):
            self.name = name
            self.icon = icon
            self.title = title
            self.menu = menu
            self.started = False
            self.stopped = False
            self.updated = 0
            self.notifications = []

        def run_detached(self):
            self.started = True

        def update_menu(self):
            self.updated += 1

        def notify(self, message, title=None):
            self.notifications.append((message, title))

        def stop(self):
            self.stopped = True

    module.MenuItem = FakeMenuItem
    module.Menu = FakeMenu
    module.Icon = FakeIcon
    return module


class HtmlReportEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.engine = Engine(Path(cls.temp.name) / "release.db")

    @classmethod
    def tearDownClass(cls):
        del cls.engine
        cls.temp.cleanup()

    def test_dev_run_renders_complete_html_with_6_svgs_tier1_whatif_and_faithful_shop(self):
        before_hash = _sha256_bytes(DEV_RUN_SHOP)
        doc = html_report.render_run_review_html(DEV_RUN_SHOP, engine=self.engine)
        after_hash = _sha256_bytes(DEV_RUN_SHOP)
        self.assertEqual(before_hash, after_hash)

        # Self-contained HTML with zero external CDN/network references.
        self.assertTrue(doc.startswith("<!DOCTYPE html>"))
        self.assertIn('<html lang="zh-CN">', doc)
        self.assertIn("</html>", doc)
        self.assertEqual(re.findall(r"https?://", doc), [])
        self.assertIn("prefers-color-scheme: dark", doc)
        self.assertIn('data-theme="dark"', doc)

        # Overview hero card facts.
        self.assertIn("铁甲战士", doc)
        self.assertIn("IRONCLAD", doc)
        self.assertIn("进阶 2", doc)
        self.assertIn("v0.98.2", doc)
        self.assertIn("知识恶魔", doc)
        self.assertIn("到达第 2 幕", doc)
        self.assertIn("12 张", doc)
        self.assertIn("商店“买或离开”一致性", doc)
        self.assertIn("同为消费但具体项不同", doc)

        # All 6 capability SVG charts from deck_trend.
        self.assertEqual(doc.count('<svg class="dim-svg"'), 6)
        for dim in ("frontload", "scaling", "aoe", "defense", "cycle", "energy"):
            self.assertIn(f'data-dim="{dim}"', doc)
        self.assertIn("<polyline", doc)
        self.assertIn("<circle", doc)

        # Tier-1 & Tier-2 disagreement cards + deterministic what_if probes.
        self.assertCountEqual(DISAGREEMENT_CARD.findall(doc), DEV_RUN_SHOP_DISAGREEMENTS)
        self.assertGreaterEqual(doc.count('class="subblock whatif-box"'), 3)

        # Faithful shop display: F15-shop bought removal only while engine top is OFFERING (祭品).
        f15_match = re.search(
            r'<tr[^>]*data-kind="shop"[^>]*>.*?F15.*?</tr>',
            doc,
            re.DOTALL,
        )
        self.assertIsNotNone(f15_match)
        f15_row = f15_match.group(0)
        self.assertIn('<td class="choice-cell">删牌</td>', f15_row)
        self.assertIn("<td>祭品</td>", f15_row)
        self.assertIn("一致（均选择消费，具体购买项不同）", f15_row)
        self.assertNotIn('<td class="choice-cell">祭品</td>', f15_row)

        # F05-shop bought both SHRUG_IT_OFF (耸肩无视) and removal (删牌).
        f05_match = re.search(
            r'<tr[^>]*data-kind="shop"[^>]*>.*?F05.*?</tr>',
            doc,
            re.DOTALL,
        )
        self.assertIsNotNone(f05_match)
        self.assertIn("耸肩无视（共购：耸肩无视、删牌）", f05_match.group(0))
        self.assertIn("证据 B（估算参考）", f05_match.group(0))
        self.assertIn("基础稀有度估算", f05_match.group(0))

        # Evidence grade A / B / C overview, badges, and counts.
        reviewed = review_file(self.engine, DEV_RUN_SHOP)
        ec = reviewed.summary()["evidence_counts"]
        self.assertIn('id="evidence-overview"', doc)
        self.assertIn("证据 A", doc)
        self.assertIn("证据 B（估算参考）", doc)
        self.assertIn("证据 C（不评价）", doc)
        self.assertIn(f"证据 A/B/C: {ec['A']}/{ec['B']}/{ec['C']}", doc)
        self.assertIn("<th>证据等级</th>", doc)
        self.assertIn('data-evidence="A"', doc)
        self.assertIn('data-evidence="B"', doc)

    def test_shop_disagreement_stays_in_tier2_with_prominent_grade_b_estimated_price_warning(self):
        reviewed = review_file(self.engine, DEV_RUN_SHOP)
        shop_rec = reviewed.decision("F05-shop").record
        # Simulate a high-gap shop buy-vs-leave disagreement; Grade B must cap it at Tier-2.
        shop_rec["chosen"] = "leave"
        shop_rec["bought"] = []
        shop_rec["buy_or_leave_agree"] = False
        shop_rec["tier"] = 2
        shop_rec["gap"] = 6.4
        shop_rec["not_strict_because"] = ["shop_price_estimated"]
        shop_rec["evidence_grade"] = "B"
        shop_rec["evidence_reason"] = "商店价格按基础稀有度估算（不含打折/会员卡等），仅供参考"

        doc = html_report.render_review_html(reviewed)
        self.assertNotIn('<article class="decision-card card-tier1" id="decision-F05-shop"', doc)
        self.assertIn(
            '<article class="decision-card card-tier2" id="decision-F05-shop" data-tier="2" data-kind="shop" data-evidence="B">',
            doc,
        )
        self.assertIn("evidence-callout-shop", doc)
        self.assertIn("商店价格为估算基础价", doc)
        self.assertIn("不直接定性为玩家失误", doc)
        self.assertEqual(doc.count('<svg class="dim-svg"'), 6)
        self.assertEqual(re.findall(r"https?://", doc), [])

    def test_dev_single_card_reward_and_zero_tier1_run_handles_edge_cases(self):
        before_hash = _sha256_bytes(DEV_RUN_ONE_CARD)
        doc = html_report.render_run_review_html(DEV_RUN_ONE_CARD, engine=self.engine)
        self.assertEqual(before_hash, _sha256_bytes(DEV_RUN_ONE_CARD))
        self.assertEqual(doc.count('<svg class="dim-svg"'), 6)
        self.assertIn("静默猎手", doc)
        self.assertIn("本局未发现引擎高把握且分差明显的 Tier-1 分歧", doc)
        self.assertIn("status-skipped", doc)

    def test_dev_win_run_with_skipped_decisions_and_unscored_disclosure(self):
        before_hash = _sha256_bytes(DEV_RUN_WIN)
        doc = html_report.render_run_review_html(DEV_RUN_WIN, engine=self.engine)
        self.assertEqual(before_hash, _sha256_bytes(DEV_RUN_WIN))
        self.assertIn("胜利通关", doc)
        self.assertIn("VICTORY", doc)
        self.assertEqual(doc.count('<svg class="dim-svg"'), 6)
        self.assertIn("未计分效果诚实披露", doc)
        self.assertIn("Boss 不在当前数据目录中", doc)
        self.assertIn("证据 C（不评价）", doc)
        self.assertIn('data-evidence="C"', doc)

    def test_unscored_shop_purchase_is_not_misreported_as_engine_top(self):
        # 1791474137.run now recovers F03-shop's bought CARD.HAUNT from cards_gained;
        # copy to a temp .run file and replace F03's purchase with an unmodeled
        # relic (not in shop offers) so bought_unscored >= 1 is genuinely exercised.
        before_hash = _sha256_bytes(UNSCORED_SHOP_RUN)
        with tempfile.TemporaryDirectory() as tempdir:
            temp_run_path = Path(tempdir) / UNSCORED_SHOP_RUN.name
            shutil.copy2(UNSCORED_SHOP_RUN, temp_run_path)
            run_data = load_run(temp_run_path)

            floor = 0
            shop_frame = None
            for act_points in run_data.get("map_point_history") or ():
                for frame in act_points:
                    floor += 1
                    if floor == 3:
                        self.assertEqual(frame.get("map_point_type"), "shop")
                        shop_frame = frame
                        break
                if shop_frame is not None:
                    break
            self.assertIsNotNone(shop_frame)

            shop_stats = shop_frame["player_stats"][0]
            shop_stats["cards_gained"] = [
                card for card in shop_stats.get("cards_gained") or ()
                if card.get("id") != "CARD.HAUNT"
            ]
            shop_stats["bought_relics"] = ["RELIC.UNMODELED_MYSTERY_RELIC"]

            # Keep final deck & later rest-site upgrade consistent with removing CARD.HAUNT.
            player = run_data["players"][0]
            player["deck"] = [
                card for card in player.get("deck") or ()
                if card.get("id") != "CARD.HAUNT"
            ]
            for card in player["deck"]:
                if card.get("id") == "CARD.BODYGUARD":
                    card["current_upgrade_level"] = 1
                    break
            for act_points in run_data.get("map_point_history") or ():
                for frame in act_points:
                    pstats = (frame.get("player_stats") or [{}])[0]
                    upgraded = pstats.get("upgraded_cards") or []
                    if "CARD.HAUNT" in upgraded:
                        pstats["upgraded_cards"] = [
                            "CARD.BODYGUARD" if cid == "CARD.HAUNT" else cid
                            for cid in upgraded
                        ]

            temp_run_path.write_text(json.dumps(run_data), encoding="utf-8")

            review = review_file(self.engine, temp_run_path)
            doc = html_report.render_run_review_html(temp_run_path, engine=self.engine)
            self.assertEqual(before_hash, _sha256_bytes(UNSCORED_SHOP_RUN))
            self.assertEqual(review.warnings, [])

            f03_rec = review.decision("F03-shop").record
            self.assertGreaterEqual(int(f03_rec.get("bought_unscored") or 0), 1)
            self.assertEqual(f03_rec.get("chosen"), "bought_unscored")
            self.assertEqual(f03_rec.get("evidence_grade"), "C")
            self.assertIsNone(f03_rec.get("tier"))
            self.assertIsNone(f03_rec.get("buy_or_leave_agree"))
            top_id = f03_rec.get("engine_top")
            self.assertIsNotNone(top_id)
            top_name = html_report._esc(html_report._option_name(f03_rec, top_id))

            f03_match = re.search(
                r'<tr[^>]*data-kind="shop"[^>]*>.*?F03.*?</tr>',
                doc,
                re.DOTALL,
            )
            self.assertIsNotNone(f03_match)
            f03_row = f03_match.group(0)
            self.assertIn('data-evidence="C"', f03_row)
            self.assertIn("证据 C", f03_row)
            self.assertIn("未计分", f03_row)
            self.assertIn('<td class="choice-cell">已购买（1 项未计分商品）</td>', f03_row)
            self.assertIn(f"<td>{top_name}</td>", f03_row)
            self.assertNotIn(f'<td class="choice-cell">{top_name}</td>', f03_row)

            # Variant where a high-value card (GRAVE_WARDEN / 守墓人) is offered in
            # the shop: choice-cell still faithfully reports the unscored purchase
            # at Grade C and never misreports engine_top as the player's purchase.
            buy_run = copy.deepcopy(run_data)
            buy_run["map_point_history"][0][2]["player_stats"][0]["card_choices"][1]["card"]["id"] = "CARD.GRAVE_WARDEN"
            buy_review = RunReview(self.engine, buy_run, "1791474137-buy")
            buy_rec = buy_review.decision("F03-shop").record
            self.assertGreaterEqual(int(buy_rec.get("bought_unscored") or 0), 1)
            self.assertEqual(buy_rec.get("evidence_grade"), "C")
            buy_top_id = buy_rec.get("engine_top")
            self.assertIsNotNone(buy_top_id)
            buy_top_name = html_report._esc(html_report._option_name(buy_rec, buy_top_id))

            buy_doc = html_report.render_review_html(buy_review)
            buy_f03_match = re.search(
                r'<tr[^>]*data-kind="shop"[^>]*>.*?F03.*?</tr>',
                buy_doc,
                re.DOTALL,
            )
            self.assertIsNotNone(buy_f03_match)
            buy_f03_row = buy_f03_match.group(0)
            self.assertIn('data-evidence="C"', buy_f03_row)
            self.assertIn("证据 C", buy_f03_row)
            self.assertIn("未计分", buy_f03_row)
            self.assertIn('<td class="choice-cell">已购买（1 项未计分商品）</td>', buy_f03_row)
            self.assertIn(f"<td>{buy_top_name}</td>", buy_f03_row)
            self.assertNotIn(f'<td class="choice-cell">{buy_top_name}</td>', buy_f03_row)

    def test_collected_single_player_run_renders_end_to_end_readonly(self):
        if not COLLECTED_ROOT.is_dir():
            self.skipTest("build/collected-runs not present")
        candidates = sorted(
            COLLECTED_ROOT.glob("**/saves/history/*.run"),
            key=lambda p: int(p.stem) if p.stem.isdigit() else -1,
            reverse=True,
        )
        chosen = None
        for path in candidates:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not raw.get("was_abandoned") and len(raw.get("players") or ()) == 1:
                chosen = path
                break
        if chosen is None:
            self.skipTest("no finished single-player run in build/collected-runs")

        before_hash = _sha256_bytes(chosen)
        doc = html_report.render_run_review_html(chosen, engine=self.engine)
        self.assertEqual(before_hash, _sha256_bytes(chosen))
        self.assertTrue(doc.startswith("<!DOCTYPE html>"))
        self.assertEqual(doc.count('<svg class="dim-svg"'), 6)
        self.assertEqual(re.findall(r"https?://", doc), [])
        self.assertIn('id="decision-ledger"', doc)

    def test_cli_entrypoint_writes_html_atomically_and_handles_missing_file(self):
        with tempfile.TemporaryDirectory() as tempdir:
            out_path = Path(tempdir) / "nested" / "report.html"
            with patch.object(html_report, "_get_default_engine", return_value=self.engine):
                code = html_report.main([str(DEV_RUN_SHOP), "-o", str(out_path)])
            self.assertEqual(code, 0)
            self.assertTrue(out_path.is_file())
            self.assertEqual(list(out_path.parent.glob("*.tmp")), [])
            text = out_path.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", text)
            self.assertEqual(text.count('<svg class="dim-svg"'), 6)

            missing_code = html_report.main([str(Path(tempdir) / "does-not-exist.run")])
            self.assertEqual(missing_code, 1)


class PostRunReviewServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.engine = Engine(Path(cls.temp.name) / "release.db")

    @classmethod
    def tearDownClass(cls):
        del cls.engine
        cls.temp.cleanup()

    def _history_dir(self, root: Path, profile: str = "modded/profile1") -> Path:
        folder = root / "steam" / STEAM_ID / profile / "saves" / "history"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def test_find_latest_run_file_orders_by_mtime_and_timestamp_and_skips_unreviewable(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            history = root / "steam"
            p1 = self._history_dir(root, "profile1")
            p2 = self._history_dir(root, "modded/profile1")

            older = p1 / "1772000001.run"
            newer_same_sec = p2 / "1773034032.run"
            shutil.copy2(DEV_RUN_ONE_CARD, older)
            shutil.copy2(DEV_RUN_SHOP, newer_same_sec)
            os.utime(older, (1_700_000_000, 1_700_000_000))
            os.utime(newer_same_sec, (1_700_000_000, 1_700_000_000))
            self.assertEqual(find_latest_run_file(history), newer_same_sec)

            # Explicit newer mtime overrides filename timestamp.
            os.utime(older, (1_700_000_500, 1_700_000_500))
            self.assertEqual(find_latest_run_file(history), older)

            # Newer abandoned and multiplayer runs are skipped when skip_unreviewable=True.
            raw = json.loads(DEV_RUN_SHOP.read_text(encoding="utf-8"))
            abandoned = p2 / "1779999998.run"
            abandoned.write_text(json.dumps(dict(raw, was_abandoned=True)), encoding="utf-8")
            multiplayer = p2 / "1779999999.run"
            multiplayer.write_text(json.dumps(dict(raw, players=raw["players"] * 2)), encoding="utf-8")
            os.utime(abandoned, (1_700_001_000, 1_700_001_000))
            os.utime(multiplayer, (1_700_002_000, 1_700_002_000))

            self.assertEqual(list_recent_run_files(history)[0], multiplayer)
            self.assertEqual(find_latest_run_file(history, skip_unreviewable=False), multiplayer)
            self.assertEqual(find_latest_run_file(history, skip_unreviewable=True), older)

    def test_empty_or_missing_history_root_notifies_friendly_message(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            notices = []
            opened = []
            result = generate_and_open_latest_review(
                exchange_dir=root / "exchange",
                history_root=root / "missing-steam",
                engine=self.engine,
                opener=opened.append,
                notify=notices.append,
            )
            self.assertFalse(result.ok)
            self.assertEqual(result.status, "no_runs")
            self.assertEqual(result.message, NO_RUNS_MESSAGE)
            self.assertEqual(notices, [NO_RUNS_MESSAGE])
            self.assertEqual(opened, [])

    def test_only_abandoned_runs_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            folder = self._history_dir(root)
            raw = json.loads(DEV_RUN_SHOP.read_text(encoding="utf-8"))
            (folder / "1790000001.run").write_text(
                json.dumps(dict(raw, was_abandoned=True)),
                encoding="utf-8",
            )
            notices = []
            opened = []
            result = generate_and_open_latest_review(
                exchange_dir=root / "exchange",
                history_root=root / "steam",
                engine=self.engine,
                opener=opened.append,
                notify=notices.append,
            )
            self.assertFalse(result.ok)
            self.assertEqual(result.status, "unreviewable")
            self.assertEqual(result.message, NO_REVIEWABLE_RUN_MESSAGE)
            self.assertEqual(notices, [NO_REVIEWABLE_RUN_MESSAGE])
            self.assertEqual(opened, [])

    def test_generate_and_open_latest_review_writes_atomically_without_modifying_run(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            folder = self._history_dir(root)
            run_copy = folder / DEV_RUN_SHOP.name
            shutil.copy2(DEV_RUN_SHOP, run_copy)
            before_hash = _sha256_bytes(run_copy)
            before_files = sorted(p.name for p in folder.iterdir())

            exchange = root / "exchange"
            opened = []
            notices = []
            with patch("realtime.post_run_review.subprocess.Popen") as popen_mock:
                result = generate_and_open_latest_review(
                    exchange_dir=exchange,
                    history_root=root / "steam",
                    engine=self.engine,
                    opener=opened.append,
                    notify=notices.append,
                )

            self.assertTrue(result.ok)
            self.assertEqual(result.status, "opened")
            self.assertEqual(result.run_id, DEV_RUN_SHOP.stem)
            expected_out = review_output_path(exchange, DEV_RUN_SHOP.stem)
            self.assertEqual(result.report_path, expected_out)
            self.assertTrue(expected_out.is_file())
            self.assertEqual(list(expected_out.parent.glob("*.tmp")), [])
            self.assertEqual(opened, [expected_out])
            self.assertEqual(len(notices), 1)
            self.assertIn(DEV_RUN_SHOP.stem, notices[0])
            popen_mock.assert_not_called()

            # Game history folder & .run bytes remain strictly untouched.
            self.assertEqual(_sha256_bytes(run_copy), before_hash)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), before_files)

            html_text = expected_out.read_text(encoding="utf-8")
            self.assertEqual(html_text.count('<svg class="dim-svg"'), 6)
            self.assertIn("铁甲战士", html_text)

    def test_optional_ai_coach_cli_only_runs_when_explicitly_enabled(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            folder = self._history_dir(root)
            run_copy = folder / DEV_RUN_ONE_CARD.name
            shutil.copy2(DEV_RUN_ONE_CARD, run_copy)
            exchange = root / "exchange"

            # 1. Valid quoted executable path with spaces passes --out <dir> (never -o).
            spaced_dir = root / "Program Files" / "STS2 Coach"
            spaced_dir.mkdir(parents=True)
            fake_exe = spaced_dir / "sts2-coach.exe"
            fake_exe.write_text("", encoding="utf-8")

            opened = []
            env = {
                "STS2_GUIDE_ENABLE_AI_COACH": "1",
                "STS2_GUIDE_COACH_CMD": f'"{fake_exe}" review',
            }
            with (
                patch.dict(os.environ, env, clear=False),
                patch("realtime.post_run_review.subprocess.Popen") as popen_mock,
            ):
                result = generate_and_open_latest_review(
                    exchange_dir=exchange,
                    history_root=root / "steam",
                    engine=self.engine,
                    opener=opened.append,
                )
            self.assertTrue(result.ok)
            self.assertEqual(len(opened), 1)
            popen_mock.assert_called_once()
            argv = popen_mock.call_args.args[0]
            self.assertEqual(argv[:2], [str(fake_exe), "review"])
            self.assertEqual(argv[2], str(run_copy))
            self.assertEqual(argv[3], "--out")
            self.assertEqual(argv[4], str(result.report_path.parent / "coach"))

            # 2. Missing executable is rejected cleanly without spawning Popen.
            missing_env = {
                "STS2_GUIDE_ENABLE_AI_COACH": "1",
                "STS2_GUIDE_COACH_CMD": f'"{spaced_dir / "nonexistent-coach.exe"}" review',
            }
            with (
                patch.dict(os.environ, missing_env, clear=False),
                patch("realtime.post_run_review.subprocess.Popen") as missing_popen,
            ):
                res2 = generate_and_open_latest_review(
                    exchange_dir=exchange,
                    history_root=root / "steam",
                    engine=self.engine,
                    opener=opened.append,
                )
            self.assertTrue(res2.ok)
            missing_popen.assert_not_called()

    def test_post_run_review_action_runs_async_guards_concurrency_and_isolates_errors(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            folder = self._history_dir(root)
            shutil.copy2(DEV_RUN_ONE_CARD, folder / DEV_RUN_ONE_CARD.name)
            opened = []
            notices = []
            action = PostRunReviewAction(
                exchange_dir=root / "exchange",
                history_root=root / "steam",
                engine=self.engine,
                opener=opened.append,
                notify=notices.append,
                background=True,
                allow_optional_coach=False,
            )
            action()
            self.assertTrue(action.wait(timeout=15.0))
            self.assertIsNotNone(action.last_result)
            self.assertTrue(action.last_result.ok)
            self.assertEqual(len(opened), 1)

            # Concurrency guard: while lock is held, clicking again notifies busy and returns immediately.
            busy_notices = []
            blocker = threading.Event()
            release = threading.Event()

            def slow_generate(**_kwargs):
                blocker.set()
                release.wait(timeout=5.0)
                return action.last_result

            guarded = PostRunReviewAction(
                exchange_dir=root / "exchange",
                history_root=root / "steam",
                notify=busy_notices.append,
                background=True,
            )
            with patch("realtime.post_run_review.generate_and_open_latest_review", side_effect=slow_generate):
                guarded()
                self.assertTrue(blocker.wait(timeout=2.0))
                guarded()
                release.set()
                self.assertTrue(guarded.wait(timeout=5.0))
            self.assertIn(BUSY_MESSAGE, busy_notices)

            # Unexpected error is caught, logged, and reported via notify without raising.
            err_notices = []
            with patch("review.html_report.render_run_review_html", side_effect=RuntimeError("boom")):
                err_res = generate_and_open_latest_review(
                    exchange_dir=root / "exchange",
                    history_root=root / "steam",
                    engine=self.engine,
                    notify=err_notices.append,
                )
            self.assertFalse(err_res.ok)
            self.assertEqual(err_res.status, "error")
            self.assertEqual(err_notices, [ERROR_MESSAGE])

    def test_frozen_sqlite_only_review_without_knowledge_json_renders_chinese_names(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            release_db = root / "sts2-guide-template.db"
            build_release_database(
                release_db,
                ROOT / "data" / "knowledge.json",
                ROOT / "data" / "community_scores.json",
            )
            folder = self._history_dir(root)
            shutil.copy2(DEV_RUN_SHOP, folder / DEV_RUN_SHOP.name)
            exchange = root / "exchange"
            opened = []
            notices = []

            with (
                patch("review.engine.KNOWLEDGE_PATH", root / "missing-knowledge.json"),
                patch("realtime.post_run_review.subprocess.Popen") as popen_mock,
            ):
                result = generate_and_open_latest_review(
                    exchange_dir=exchange,
                    history_root=root / "steam",
                    database_path=release_db,
                    opener=opened.append,
                    notify=notices.append,
                )

            self.assertTrue(result.ok, result.message)
            self.assertEqual(result.status, "opened")
            self.assertEqual(len(opened), 1)
            self.assertIsNotNone(result.report_path)
            self.assertTrue(result.report_path.is_file())
            popen_mock.assert_not_called()

            html_text = result.report_path.read_text(encoding="utf-8")
            self.assertEqual(html_text.count('<svg class="dim-svg"'), 6)
            self.assertIn("铁甲战士", html_text)
            self.assertIn("知识恶魔", html_text)
            self.assertIn("祭品", html_text)
            self.assertIn("耸肩无视", html_text)
            self.assertIn("燃烧之血", html_text)
            self.assertCountEqual(
                DISAGREEMENT_CARD.findall(html_text), DEV_RUN_SHOP_DISAGREEMENTS
            )

    def test_frozen_meipass_fallback_resolves_template_db_and_combat_calibration(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            meipass = root / "meipass"
            (meipass / "data").mkdir(parents=True)
            (meipass / "packaging").mkdir(parents=True)
            bundled_db = meipass / "data" / "sts2-guide-template.db"
            build_release_database(
                bundled_db,
                ROOT / "data" / "knowledge.json",
                ROOT / "data" / "community_scores.json",
            )
            shutil.copy2(
                ROOT / "data" / "combat_calibration.json",
                meipass / "data" / "combat_calibration.json",
            )
            shutil.copy2(
                ROOT / "packaging" / "compatibility.json",
                meipass / "packaging" / "compatibility.json",
            )
            folder = self._history_dir(root)
            shutil.copy2(DEV_RUN_SHOP, folder / DEV_RUN_SHOP.name)
            opened = []

            args = SimpleNamespace(
                compatibility_manifest=meipass / "packaging" / "compatibility.json",
                install_receipt=root / "missing-install.json",
                game_dir=None,
                database=root / "not-yet-created-runtime.db",
                output=root / "advice-event.json",
                log_file=root / "controller.log",
                worker_log_file=root / "worker.log",
                runtime_status=root / "runtime-status.json",
                checkpoint=root / "exchange" / "active-run.json",
                poll_interval=0.1,
                drain_seconds=2.0,
                worker_stop_timeout=1.0,
            )

            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "_MEIPASS", str(meipass), create=True),
                patch("review.engine.KNOWLEDGE_PATH", root / "missing-knowledge.json"),
                patch(
                    "realtime.public_beta.discover_game_directory",
                    return_value=DiscoveryResult(None, None, ("game_directory_not_found",)),
                ),
                patch("realtime.public_beta.CtypesKernelApi", return_value=object()),
            ):
                self.assertEqual(
                    default_calibration_path(),
                    meipass / "data" / "combat_calibration.json",
                )
                self.assertIsNotNone(load_calibration_model())

                frozen_engine = Engine()
                self.assertEqual(frozen_engine.database, bundled_db)
                self.assertEqual(frozen_engine.catalog.name("card", "OFFERING"), "祭品")
                self.assertEqual(frozen_engine.catalog.name("relic", "BURNING_BLOOD"), "燃烧之血")
                self.assertEqual(frozen_engine.catalog.name("potion", "STRENGTH_POTION"), "力量药水")
                self.assertEqual(frozen_engine.catalog.name("encounter", "KNOWLEDGE_DEMON_BOSS"), "知识恶魔")
                self.assertEqual(frozen_engine.catalog.name("potion", "UNKNOWN_POTION"), "UNKNOWN_POTION")

                controller = build_public_beta_controller(args)
                action = controller.tray.backend._open_latest_review
                self.assertEqual(action.database_path, bundled_db)
                action.history_root = root / "steam"
                action.opener = opened.append
                action.background = False
                res = action.run_sync()

            self.assertTrue(res.ok, res.message)
            self.assertEqual(len(opened), 1)
            html_text = opened[0].read_text(encoding="utf-8")
            self.assertIn("铁甲战士", html_text)
            self.assertIn("知识恶魔", html_text)
            self.assertIn("祭品", html_text)
            self.assertIn("燃烧之血", html_text)


class TrayMenuIntegrationTests(unittest.TestCase):
    def test_pystray_menu_mounts_review_item_next_to_export_and_handles_click_and_notify(self):
        fake_pystray = _make_fake_pystray()
        clicked = []

        def broken_action():
            raise RuntimeError("isolated tray error")

        tray = PystrayTrayBackend(
            open_logs=lambda: clicked.append("logs"),
            open_latest_review=lambda: clicked.append("review"),
            export_run_records=lambda: clicked.append("records"),
            export_diagnostics=broken_action,
        )
        with patch.dict(sys.modules, {"pystray": fake_pystray}):
            tray.start(lambda: clicked.append("exit"))
            self.assertIsNotNone(tray._icon)
            self.assertTrue(tray._icon.started)

            items = [item for item in tray._icon.menu.items if item is not fake_pystray.Menu.SEPARATOR]
            labels = [item.resolve_text() for item in items]
            self.assertIn("打开最近一局赛后复盘", labels)
            self.assertIn("导出对局记录", labels)
            self.assertIn("导出脱敏诊断", labels)
            review_idx = labels.index("打开最近一局赛后复盘")
            records_idx = labels.index("导出对局记录")
            self.assertEqual(abs(review_idx - records_idx), 1)

            # Click review menu item.
            review_item = items[review_idx]
            review_item.action(tray._icon, review_item)
            self.assertEqual(clicked, ["review"])

            # Failing callback is isolated and does not crash tray.
            diag_item = items[labels.index("导出脱敏诊断")]
            diag_item.action(tray._icon, diag_item)

            # Tray notify updates last_notice, calls icon.notify, and reveals notice status line.
            notice_items = [item for item in items if callable(item.visible)]
            self.assertEqual(len(notice_items), 1)
            self.assertFalse(notice_items[0].is_visible())

            tray.notify(NO_RUNS_MESSAGE)
            self.assertEqual(tray.last_notice, NO_RUNS_MESSAGE)
            self.assertEqual(tray._icon.notifications[-1], (NO_RUNS_MESSAGE, "STS2 Guide"))
            self.assertTrue(notice_items[0].is_visible())
            self.assertIn(NO_RUNS_MESSAGE, notice_items[0].resolve_text())
            tray.stop()

    def test_public_beta_controller_wires_post_run_review_menu_safely(self):
        fake_pystray = _make_fake_pystray()
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            args = SimpleNamespace(
                compatibility_manifest=ROOT / "packaging" / "compatibility.json",
                install_receipt=root / "missing-install.json",
                game_dir=None,
                output=root / "advice-event.json",
                log_file=root / "controller.log",
                worker_log_file=root / "worker.log",
                runtime_status=root / "runtime-status.json",
                checkpoint=root / "active-run.json",
                poll_interval=0.1,
                drain_seconds=2.0,
                worker_stop_timeout=1.0,
            )
            with (
                patch(
                    "realtime.public_beta.discover_game_directory",
                    return_value=DiscoveryResult(None, None, ("game_directory_not_found",)),
                ),
                patch("realtime.public_beta.CtypesKernelApi", return_value=object()),
            ):
                controller = build_public_beta_controller(args)

            graphical = controller.tray.backend
            self.assertIsInstance(graphical._open_latest_review, PostRunReviewAction)
            graphical._open_latest_review.history_root = root / "empty-steam"
            graphical._open_latest_review.background = False

            with patch.dict(sys.modules, {"pystray": fake_pystray}):
                graphical.start(lambda: None)
                items = [
                    item
                    for item in graphical._icon.menu.items
                    if item is not fake_pystray.Menu.SEPARATOR
                ]
                review_item = next(
                    item for item in items if item.resolve_text() == "打开最近一局赛后复盘"
                )
                review_item.action(graphical._icon, review_item)
                self.assertEqual(graphical.last_notice, NO_RUNS_MESSAGE)
                self.assertEqual(
                    graphical._icon.notifications[-1],
                    (NO_RUNS_MESSAGE, "STS2 Guide"),
                )
                graphical.stop()


if __name__ == "__main__":
    unittest.main()
