"""一键体检脚本 scripts/check.py 的单元测试（TDD）：覆盖 AST 中文注释、类型忽略、Markdown 断链、核心文档体积上限、配置/Workflow 卫生与中文修复提示。"""
from __future__ import annotations

import shutil
import types
from pathlib import Path

import pytest


# 验证 4 棵生产目录树的 AST 中文注释守卫能捕获缺失/纯英文/装饰器错位/嵌套缺失，同时豁免 tests/ 与 evals/public/
def test_check_chinese_comments_detects_missing_english_and_decorator_gaps(tmp_path: Path) -> None:
    from scripts.check import COMMENT_TREES, check_chinese_comments

    assert COMMENT_TREES == ("personal_assistant", "plugins", "scripts", "evals")

    good = tmp_path / "personal_assistant" / "ok.py"
    good.parent.mkdir(parents=True)
    good.write_text(
        "# 正常工具类\n"
        "class Ok:\n"
        "    # 多行中文注释说明\n"
        "    # detail in English\n"
        "    @staticmethod\n"
        "    def run() -> int:\n"
        "        # 内部异步辅助函数\n"
        "        async def inner() -> int:\n"
        "            return 1\n"
        "        return 1\n",
        encoding="utf-8",
    )

    bad = tmp_path / "plugins" / "bad_comments.py"
    bad.parent.mkdir(parents=True)
    bad.write_text(
        "def missing_top() -> None:\n"
        "    pass\n"
        "\n"
        "# English only comment\n"
        "class EnglishOnly:\n"
        "    @property\n"
        "    # 注释误写在装饰器下方\n"
        "    def misplaced(self) -> int:\n"
        "        async def nested_missing() -> None:\n"
        "            pass\n"
        "        return 0\n",
        encoding="utf-8",
    )

    # tests/ 与 evals/public/ 均应豁免，不触发报错
    exempt_test = tmp_path / "tests" / "test_uncommented.py"
    exempt_test.parent.mkdir(parents=True)
    exempt_test.write_text("def test_concise() -> None:\n    assert True\n", encoding="utf-8")

    ignored_public = tmp_path / "evals" / "public" / "external.py"
    ignored_public.parent.mkdir(parents=True)
    ignored_public.write_text("def third_party():\n    pass\n", encoding="utf-8")

    result = check_chinese_comments(tmp_path)
    assert result.ok is False
    assert "4 树" in result.name
    locations = {issue.location for issue in result.issues}
    assert "plugins/bad_comments.py:1" in locations
    assert "plugins/bad_comments.py:5" in locations
    assert "plugins/bad_comments.py:6" in locations
    assert "plugins/bad_comments.py:9" in locations
    assert all("tests/" not in issue.location for issue in result.issues)
    assert all("evals/public" not in issue.location for issue in result.issues)
    assert all("personal_assistant/ok.py" not in issue.location for issue in result.issues)
    assert all("修复" in issue.fix_hint or "添加" in issue.fix_hint or "中文" in issue.fix_hint for issue in result.issues)


# 验证 4 棵非测试受管目录树拦截类型忽略标记，且不误伤 tests/ 目录
def test_check_type_ignore_scans_four_trees_and_ignores_tests(tmp_path: Path) -> None:
    from scripts.check import check_type_ignore

    for tree, code in (
        ("personal_assistant", "x = 1  # type: ignore\n"),
        ("plugins", "y = 2  # type: ignore[assignment]\n"),
        ("scripts", "z = 3  #type:ignore\n"),
        ("evals", "w = 4  # type: ignore[misc]\n"),
        ("tests", "ok_in_tests = 5  # type: ignore\n"),
    ):
        file_path = tmp_path / tree / "sample.py"
        file_path.parent.mkdir(parents=True)
        file_path.write_text(code, encoding="utf-8")

    result = check_type_ignore(tmp_path)
    assert result.ok is False
    locations = {issue.location for issue in result.issues}
    assert locations == {
        "personal_assistant/sample.py:1",
        "plugins/sample.py:1",
        "scripts/sample.py:1",
        "evals/sample.py:1",
    }
    assert all("修复" in issue.fix_hint or "补全" in issue.fix_hint or "类型" in issue.fix_hint for issue in result.issues)


# 验证 Markdown 相对链接审计能捕获断链、跳过外链/页内锚点/代码块与行内代码
def test_check_markdown_links_detects_broken_and_ignores_external_and_code(tmp_path: Path) -> None:
    from scripts.check import check_markdown_links

    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs" / "real.md").write_text("# 真实文档\n", encoding="utf-8")
    (tmp_path / "docs" / "space name.md").write_text("# 含空格文档\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "# 首页\n"
        "[有效链接](docs/real.md#section)\n"
        "[外链](https://example.com/no-check)\n"
        "[页内锚点](#首页)\n"
        "`[行内代码忽略](docs/not_a_link.md)`\n"
        "``[双反引号忽略](docs/ignored_double.md)``\n"
        "```markdown\n"
        "[代码块忽略](docs/also_ignored.md)\n"
        "```\n"
        "[断链文件](docs/missing.md)\n"
        "[`代码标签断链`](docs/missing_code_label.md)\n"
        "[越界链接](../../../../etc/hosts)\n"
        "[参考有效][ok-ref]\n"
        "[参考断链][bad-ref]\n"
        "[空格有效][space-ok]\n"
        "[空格断链][space-bad]\n"
        "\n"
        "[ok-ref]: docs/real.md\n"
        "[bad-ref]: docs/missing-ref.md\n"
        "[space-ok]: <docs/space name.md>\n"
        "[space-bad]: <docs/missing space.md>\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "guide.md").write_text(
        "# 指南\n"
        "![断图](../images/none.png)\n"
        "[返回首页](../README.md)\n",
        encoding="utf-8",
    )

    result = check_markdown_links(tmp_path)
    assert result.ok is False
    locations = {issue.location for issue in result.issues}
    assert locations == {
        "README.md:10",
        "README.md:11",
        "README.md:12",
        "README.md:19",
        "README.md:21",
        "docs/guide.md:2",
    }
    assert all("链接" in issue.fix_hint or "路径" in issue.fix_hint for issue in result.issues)


# 验证配置文件（TOML/JSON/YAML）与 CI 内嵌 bash -n 语法检查能精准定位错误且兼容 GitHub 表达式
def test_check_config_and_workflows_catches_yaml_json_toml_and_bash_errors(tmp_path: Path) -> None:
    from scripts.check import check_config_and_workflows, extract_workflow_bash_blocks, validate_yaml_text

    # 1) 合法配置与包含 GitHub 表达式的合法 Workflow 应全绿
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "tools.json").write_text('{"shell": {}}\n', encoding="utf-8")
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    good_wf = (
        "name: CI\n"
        "on:\n"
        "  push:\n"
        "    branches: [main]\n"
        "jobs:\n"
        "  verify:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - name: Echo ref\n"
        "        run: echo \"${{ github.ref }}\"\n"
        "      - name: Script block\n"
        "        run: |\n"
        "          if true; then\n"
        "            echo ok\n"
        "          fi\n"
    )
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text(good_wf, encoding="utf-8")
    (tmp_path / "compose.yaml").write_text("services:\n  app:\n    image: alpine\n", encoding="utf-8")

    blocks = extract_workflow_bash_blocks(good_wf)
    assert len(blocks) == 2
    assert check_config_and_workflows(tmp_path, check_docker_compose=False).ok is True

    # 2) YAML 制表符缩进错误应被拦截
    tab_issues = validate_yaml_text("services:\n\tbad: 1\n", "compose.yaml")
    assert tab_issues and tab_issues[0].location == "compose.yaml:2"

    # 3) 破坏 JSON、TOML 与 Workflow 内嵌 bash 语法应全部报错并给出中文修复提示
    (tmp_path / "pyproject.toml").write_text("[project\nname = 'broken'\n", encoding="utf-8")
    (tmp_path / "config" / "tools.json").write_text('{"bad": }\n', encoding="utf-8")
    bad_wf = (
        "name: Broken\n"
        "jobs:\n"
        "  verify:\n"
        "    steps:\n"
        "      - name: Broken bash\n"
        "        run: |\n"
        "          if true; then\n"
        "            echo missing fi\n"
    )
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text(bad_wf, encoding="utf-8")

    bad_res = check_config_and_workflows(tmp_path, check_docker_compose=False)
    assert bad_res.ok is False
    locs = "\n".join(issue.location for issue in bad_res.issues)
    assert "pyproject.toml" in locs
    assert "config/tools.json" in locs
    if shutil.which("bash"):
        assert ".github/workflows/ci.yml" in locs
    assert all(issue.fix_hint for issue in bad_res.issues)


# 验证体检报告格式化包含清晰的中文修复建议与精确位置
def test_format_report_includes_actionable_chinese_fix_hints() -> None:
    from scripts.check import CheckIssue, CheckResult, format_report

    report = format_report(
        [
            CheckResult(name="AST 中文注释守卫", ok=True, summary="已检查 10 个文件，0 处缺失", duration_sec=0.12),
            CheckResult(name="覆盖率门禁", ok=True, summary="快速模式已跳过", skipped=True),
            CheckResult(
                name="Markdown 断链检查",
                ok=False,
                summary="发现 1 处失效相对链接",
                issues=(
                    CheckIssue(
                        location="README.md:42",
                        detail="目标不存在：docs/missing.md",
                        fix_hint="请修正 README.md 第 42 行的相对路径或补齐目标文档。",
                    ),
                ),
                duration_sec=0.05,
            ),
        ]
    )
    assert "[PASS] AST 中文注释守卫" in report
    assert "[SKIP] 覆盖率门禁" in report
    assert "[FAIL] Markdown 断链检查" in report
    assert "README.md:42" in report
    assert "修复建议：请修正 README.md 第 42 行的相对路径或补齐目标文档。" in report
    assert "体检未通过" in report


# 验证 YAML 标准库解析器正确处理列表项块标量缩进、普通标量撇号、注释尾部伪块标量与 PyYAML 冲突拦截
def test_validate_yaml_handles_list_block_scalar_apostrophes_comments_and_pyyaml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    from scripts.check import validate_yaml_text

    # 1) 列表项 `- run: |` 同级键 `env:` 不得被吞入块标量，其下未闭合引号必须被拦截
    list_block_bad = (
        "steps:\n"
        "  - run: |\n"
        "      echo hi\n"
        "    env:\n"
        '      FOO: "unclosed\n'
    )
    issues_list = validate_yaml_text(list_block_bad, "wf.yml")
    assert len(issues_list) == 1 and issues_list[0].location == "wf.yml:5"

    # 2) 普通标量中的英文撇号与方括号属于合法 YAML，不得误报未闭合引号或括号
    apostrophe_ok = (
        "name: Verify user's config\n"
        "jobs:\n"
        "  verify:\n"
        "    steps:\n"
        "      - name: Check user's [v2] setup\n"
        "        run: echo don't panic\n"
    )
    assert validate_yaml_text(apostrophe_ok, "wf.yml") == []

    # 3) 注释尾部含 `: |` 不得误判进入块标量，后续缩进错误必须暴露
    comment_header_bad = (
        "jobs:\n"
        "  verify: # note: |\n"
        '    bad: "unclosed\n'
    )
    issues_comment = validate_yaml_text(comment_header_bad, "wf.yml")
    assert len(issues_comment) == 1 and issues_comment[0].location == "wf.yml:3"

    # 4) 未闭合或多闭合流式括号必须报错，合法多行流式列表必须通过
    assert validate_yaml_text("branches: [main\n", "wf.yml")[0].location == "wf.yml:1"
    assert validate_yaml_text("branches: [main]]\n", "wf.yml")[0].location == "wf.yml:1"
    assert validate_yaml_text("branches: [\n  main,\n  dev]\n", "wf.yml") == []

    # 5) 安装 PyYAML 时先拦截 Git 冲突标记，成功解析后直接返回而不穿透进标准库兜底逻辑
    calls: list[str] = []
    fake_yaml = types.SimpleNamespace(safe_load=lambda raw: calls.append(raw))
    real_import = importlib.import_module

    # 拦截 yaml 模块导入返回假 PyYAML 实现
    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "yaml":
            return fake_yaml
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    conflict_issues = validate_yaml_text("<<<<<<< HEAD\nfoo: 1\n>>>>>>> branch\n", "wf.yml")
    assert conflict_issues and conflict_issues[0].location == "wf.yml:1"
    assert calls == []

    # 若穿透进标准库分支会因未闭合引号报错，返回空列表证明 PyYAML 成功后直接短路返回
    assert validate_yaml_text('key: "only-checked-by-pyyaml\n', "compose.yaml") == []
    assert len(calls) == 1


# 验证 Workflow bash 块提取器正确识别 `- run: |` 同级键（if/shell）、跳过非 POSIX shell 与非 run 块标量
def test_extract_workflow_bash_blocks_handles_list_item_run_siblings_and_non_posix_shell() -> None:
    from scripts.check import extract_workflow_bash_blocks

    wf = (
        "jobs:\n"
        "  verify:\n"
        "    steps:\n"
        "      - run: |\n"
        "          echo hi\n"
        "        if: success()\n"
        "      - run: |\n"
        "          print('hi')\n"
        "        shell: python\n"
        "      - name: Metadata with block scalar\n"
        "        with:\n"
        "          tags: |\n"
        "            run: echo should_not_extract\n"
    )
    blocks = extract_workflow_bash_blocks(wf)
    assert blocks == [(5, "echo hi")]


# 验证离线检索 evals 输出摘要提取器准确解析 JSON 通过率而非抓取末尾失败样本行
def test_summarize_evals_output_extracts_pass_rate_and_metrics() -> None:
    from scripts.check import _summarize_evals_output

    sample = (
        "Eval mode=search  retriever=fts5_bm25  git=deadbeef\n"
        '{"total_cases": 40, "passed_cases": 38, "pass_rate": 0.95, '
        '"mean_source_recall": 0.9483, "mean_mrr": 0.9483}\n'
        "\n"
        "Failed cases:\n"
        "  - [multi_source] demo: recall=0.5\n"
    )
    assert _summarize_evals_output(sample) == "38/40 (95.0%), recall=0.9483, MRR=0.9483"


# 验证核心文档体积上限守卫按 UTF-8 字节精准拦截 5120/6144/12288 边界、缺失文件并输出中文修复建议
def test_check_doc_size_budgets_boundaries_utf8_bytes_and_missing_files(tmp_path: Path) -> None:
    from scripts.check import DOC_SIZE_BUDGETS, check_doc_size_budgets, run_checks

    assert dict(DOC_SIZE_BUDGETS) == {
        "AGENTS.md": 5120,
        "docs/dev-log.md": 6144,
        "docs/architecture.md": 12288,
    }

    # 1) 缺失核心文档必须失败并给出明确路径与中文修复提示
    missing_res = check_doc_size_budgets(tmp_path)
    assert missing_res.ok is False
    assert {issue.location for issue in missing_res.issues} == {
        "AGENTS.md",
        "docs/dev-log.md",
        "docs/architecture.md",
    }
    assert all("补齐" in issue.fix_hint or "恢复" in issue.fix_hint for issue in missing_res.issues)

    # 2) 恰好压线 5120 / 6144 / 12288 字节（含多字节 UTF-8 中文字符，字符数远小于字节上限）应通过
    (tmp_path / "docs").mkdir(parents=True)
    # "汉"/"字"/"构" 均占 3 字节：1706*3+2=5120；2048*3=6144；4096*3=12288
    exact_agents = "汉" * 1706 + "ab"
    exact_devlog = "字" * 2048
    exact_arch = "构" * 4096
    assert len(exact_agents.encode("utf-8")) == 5120 and len(exact_agents) < 5120
    assert len(exact_devlog.encode("utf-8")) == 6144 and len(exact_devlog) < 6144
    assert len(exact_arch.encode("utf-8")) == 12288 and len(exact_arch) < 12288
    (tmp_path / "AGENTS.md").write_text(exact_agents, encoding="utf-8")
    (tmp_path / "docs" / "dev-log.md").write_text(exact_devlog, encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text(exact_arch, encoding="utf-8")

    ok_res = check_doc_size_budgets(tmp_path)
    assert ok_res.ok is True
    assert "5120/5120B" in ok_res.summary
    assert "6144/6144B" in ok_res.summary
    assert "12288/12288B" in ok_res.summary

    # 3) 超出 1 字节（5121 / 6145 / 12289 字节，Unicode 字符数仍远小于上限）必须精准失败并输出归档/原地覆盖提示
    over_agents = "汉" * 1707  # 5121 bytes, 1707 chars
    over_devlog = "字" * 2048 + "x"  # 6145 bytes, 2049 chars
    over_arch = "构" * 4096 + "x"  # 12289 bytes, 4097 chars
    assert len(over_agents.encode("utf-8")) == 5121 and len(over_agents) < 5120
    assert len(over_devlog.encode("utf-8")) == 6145 and len(over_devlog) < 6144
    assert len(over_arch.encode("utf-8")) == 12289 and len(over_arch) < 12288
    (tmp_path / "AGENTS.md").write_text(over_agents, encoding="utf-8")
    (tmp_path / "docs" / "dev-log.md").write_text(over_devlog, encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text(over_arch, encoding="utf-8")

    over_res = check_doc_size_budgets(tmp_path)
    assert over_res.ok is False
    by_loc = {issue.location: issue for issue in over_res.issues}
    assert set(by_loc) == {"AGENTS.md", "docs/dev-log.md", "docs/architecture.md"}
    assert "5121" in by_loc["AGENTS.md"].detail and "5120" in by_loc["AGENTS.md"].detail
    assert "6145" in by_loc["docs/dev-log.md"].detail and "6144" in by_loc["docs/dev-log.md"].detail
    assert "12289" in by_loc["docs/architecture.md"].detail and "12288" in by_loc["docs/architecture.md"].detail
    for issue in over_res.issues:
        assert "docs/archive/" in issue.fix_hint
        assert "原地覆盖" in issue.fix_hint

    # 4) 验证 CLI --static-only --repo-root 与 run_checks 已串联文档体积门禁且超限时真实返回退出码 1
    from scripts.check import main

    static_fail = run_checks(tmp_path, static_only=True)
    size_results = [item for item in static_fail if "体积" in item.name]
    assert len(size_results) == 1 and size_results[0].ok is False
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1

    # 恢复压线体积后 --static-only 对应项与 CLI 退出码均应转绿
    (tmp_path / "AGENTS.md").write_text(exact_agents, encoding="utf-8")
    (tmp_path / "docs" / "dev-log.md").write_text(exact_devlog, encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text(exact_arch, encoding="utf-8")
    static_pass = run_checks(tmp_path, static_only=True)
    size_results_ok = [item for item in static_pass if "体积" in item.name]
    assert len(size_results_ok) == 1 and size_results_ok[0].ok is True
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 0

    # 5) 路径被目录占用或读取失败时也应优雅报错而非抛出异常
    (tmp_path / "AGENTS.md").unlink()
    (tmp_path / "AGENTS.md").mkdir()
    dir_res = check_doc_size_budgets(tmp_path)
    assert dir_res.ok is False
    assert [issue.location for issue in dir_res.issues] == ["AGENTS.md"]


# 验证开源隐私与密钥防泄漏守卫拦截敏感文件、私钥/令牌、个人路径（含脱敏与 Git 跟踪边界），同时放行通用占位与外链
def test_check_oss_privacy_blocks_secrets_personal_paths_and_tracked_env(tmp_path: Path) -> None:
    import subprocess

    from scripts.check import check_oss_privacy, main

    # 1) 干净基线：允许 .env.example、models.example.dsl、通用占位名路径、URL 路径与二进制图片
    (tmp_path / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs" / "dev-log.md").write_text("# DevLog\n", encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text("# Arch\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("OPENAI_API_KEY=replace-me\n", encoding="utf-8")
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "models.example.dsl").write_text("use deepseek sk-demo\n", encoding="utf-8")
    (tmp_path / "docs" / "safe.md").write_text(
        "示例路径：/Users/user/proj、/home/alice/work、C:\\Users\\bob\\demo\n"
        "参考外链：https://example.com/Users/alice_real/repo\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00/Users/alice_real/secret")

    clean_res = check_oss_privacy(tmp_path)
    assert clean_res.ok is True
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 0

    # 2) 注入敏感文件、疑似真实密钥与宿主机个人路径（运行时拼接，避免测试源码本身含真实模式）
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "data" / "memory").mkdir(parents=True)
    (tmp_path / "data" / "memory" / "facts.md").write_text("- secret\n", encoding="utf-8")
    (tmp_path / "config" / "models.dsl").write_text("use deepseek sk-demo\n", encoding="utf-8")

    fake_pem = "-----BEGIN RSA " + "PRIVATE KEY-----"
    fake_ant = "sk-ant-" + "api03-" + "A" * 24
    fake_ghp = "gh" + "p_" + "B" * 36
    fake_pat = "github_" + "pat_" + "C" * 24
    fake_tg = "123456789:" + "AA" + "D" * 32 + "-"
    fake_google = "AI" + "za" + "E" * 34 + "-"
    mac_leak = "/Users/" + "alice_real/secret"
    linux_leak = "/home/" + "eden/foo"
    win_leak = "C:\\Users\\" + "bob_real\\bar"
    cjk_mac_leak = "在/Users/" + "alice_real目录下运行"
    cjk_linux_leak = "在/home/" + "eden下运行"
    md_url_leak = "[x](https://example.com)/Users/" + "alice_real/secret"
    (tmp_path / "docs" / "leaks.md").write_text(
        "\n".join(
            [
                fake_pem,
                fake_ant,
                fake_ghp,
                fake_pat,
                fake_tg,
                fake_google,
                mac_leak,
                linux_leak,
                win_leak,
                cjk_mac_leak,
                cjk_linux_leak,
                md_url_leak,
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    bad_res = check_oss_privacy(tmp_path)
    assert bad_res.ok is False
    locs = {issue.location for issue in bad_res.issues}
    assert ".env" in locs
    assert "data/memory/facts.md" in locs
    assert "config/models.dsl" in locs
    for ln in range(1, 13):
        assert f"docs/leaks.md:{ln}" in locs
    # 密钥详情必须脱敏，不得回显完整密钥
    all_details = "\n".join(issue.detail for issue in bad_res.issues)
    assert (
        fake_ant not in all_details
        and fake_ghp not in all_details
        and fake_tg not in all_details
        and fake_google not in all_details
    )
    assert all(issue.fix_hint for issue in bad_res.issues)
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1

    # 3) Git 仓库场景：仅拦截 git 已跟踪文件，未跟踪的本地 .env 不误报
    git_bin = shutil.which("git")
    if git_bin:
        git_repo = tmp_path / "git_case"
        git_repo.mkdir()
        subprocess.run([git_bin, "init", "-q"], cwd=git_repo, check=True)
        (git_repo / "README.md").write_text("# Clean\n", encoding="utf-8")
        (git_repo / ".env").write_text("LOCAL_ONLY=1\n", encoding="utf-8")
        subprocess.run([git_bin, "add", "README.md"], cwd=git_repo, check=True)
        assert check_oss_privacy(git_repo).ok is True

        subprocess.run([git_bin, "add", "-f", ".env"], cwd=git_repo, check=True)
        tracked_res = check_oss_privacy(git_repo)
        assert tracked_res.ok is False
        assert any(issue.location == ".env" for issue in tracked_res.issues)


# 验证隐形怪字符与危险控制字符守卫拦截 BiDi/零宽/BOM/NUL/C0 字符，放行转义字面量、CRLF、二进制与显式白名单
def test_check_invisible_chars_blocks_bidi_zw_nul_and_respects_allowlist(tmp_path: Path) -> None:
    from scripts.check import check_invisible_chars, main

    (tmp_path / "AGENTS.md").write_text("# Agents\r\n", encoding="utf-8")
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs" / "dev-log.md").write_text("# DevLog\n", encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text("# Arch\n", encoding="utf-8")
    # Python 转义字面量与二进制图片中的空字节不得误报
    (tmp_path / "docs" / "escaped.py").write_text('PAYLOAD = "\\u200b\\u202e\\x00"\n', encoding="utf-8")
    (tmp_path / "docs" / "icon.png").write_bytes(b"\x89PNG\x00\x00\xe2\x80\xae")

    assert check_invisible_chars(tmp_path).ok is True
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 0

    # 注入原始 BiDi 覆写、零宽空格、BOM、NUL、纵向制表符与行内孤立 CR（CRLF 正常文件仍放行）
    bad_file = tmp_path / "docs" / "poison.md"
    bad_file.write_bytes(
        (
            "line1 ok\n"
            "bidi " + "\u202e" + " here\n"
            "zwsp " + "\u200b" + " here\n"
            "\ufeffbom line\n"
            "nul " + "\x00" + " byte\n"
            "vt " + "\x0b" + " ctrl\n"
            "x = 1  # ok\rhidden_payload = True\n"
        ).encode("utf-8")
    )

    bad_res = check_invisible_chars(tmp_path)
    assert bad_res.ok is False
    by_loc = {issue.location: issue for issue in bad_res.issues}
    assert "docs/poison.md:2:6" in by_loc and "U+202E" in by_loc["docs/poison.md:2:6"].detail
    assert "docs/poison.md:3:6" in by_loc and "U+200B" in by_loc["docs/poison.md:3:6"].detail
    assert "docs/poison.md:4:1" in by_loc and "U+FEFF" in by_loc["docs/poison.md:4:1"].detail
    assert "docs/poison.md:5:5" in by_loc and "U+0000" in by_loc["docs/poison.md:5:5"].detail
    assert "docs/poison.md:6:4" in by_loc and "U+000B" in by_loc["docs/poison.md:6:4"].detail
    assert "docs/poison.md:7:12" in by_loc and "U+000D" in by_loc["docs/poison.md:7:12"].detail
    assert all("转义字面量" in issue.fix_hint for issue in bad_res.issues)
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1

    # 显式白名单放行安全测试夹具文件
    allow_res = check_invisible_chars(tmp_path, allowed_files=frozenset({"docs/poison.md"}))
    assert allow_res.ok is True


# 验证测试卫生与防假测试棘轮守卫拦截孤儿文件、空测试壳、多种生产源码抓取写法与过期棘轮，同时不误伤 tmp_path 与配置文件
def test_check_test_hygiene_blocks_orphans_source_scraping_and_stale_ratchet(tmp_path: Path) -> None:
    from scripts.check import check_test_hygiene, main

    (tmp_path / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs" / "dev-log.md").write_text("# DevLog\n", encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text("# Arch\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir(parents=True)

    # 1) 合法基线：conftest.py / __init__.py / _helper.py + 读取 tmp_path / TemporaryDirectory / if 分支临时路径 / Test* 类均全绿
    (tests_dir / "__init__.py").write_text("", encoding="utf-8")
    (tests_dir / "conftest.py").write_text("# 公共夹具\n", encoding="utf-8")
    (tests_dir / "_helpers.py").write_text("# 辅助函数\ndef helper() -> int:\n    return 1\n", encoding="utf-8")
    (tests_dir / "test_behavior.py").write_text(
        "from pathlib import Path\n"
        "from tempfile import TemporaryDirectory\n"
        "# 读取 tmp_path、分支绑定临时目录、直接导入的 TemporaryDirectory 与配置文件不应触发误报\n"
        "def test_ok(tmp_path: Path) -> None:\n"
        "    if True:\n"
        "        root = tmp_path / 'sub'\n"
        "    fake = root / 'personal_assistant' / 'demo.py'\n"
        "    fake.parent.mkdir(parents=True)\n"
        "    fake.write_text('x = 1\\n', encoding='utf-8')\n"
        "    assert 'x = 1' in fake.read_text(encoding='utf-8')\n"
        "    with TemporaryDirectory() as td:\n"
        "        p2 = Path(td) / 'personal_assistant' / 'a.py'\n"
        "        p2.parent.mkdir(parents=True)\n"
        "        p2.write_text('ok\\n', encoding='utf-8')\n"
        "        assert p2.read_text(encoding='utf-8') == 'ok\\n'\n"
        "    cfg = (Path(__file__).resolve().parent.parent / 'config' / 'tools.json')\n"
        "    assert cfg.name == 'tools.json'\n",
        encoding="utf-8",
    )
    (tests_dir / "test_class_ok.py").write_text(
        "# 合法顶层 Test* 测试类应通过\n"
        "class TestValid:\n"
        "    # 含 test_* 方法\n"
        "    def test_case(self) -> None:\n"
        "        assert True\n",
        encoding="utf-8",
    )
    assert check_test_hygiene(tmp_path).ok is True
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 0

    # 2) 孤儿文件（含子目录）与各类伪空壳（无定义、空 Test* 类、嵌套隐藏 test_*）均必须被拦截
    (tests_dir / "rogue_checks.py").write_text("# 孤儿测试\ndef test_orphan() -> None:\n    pass\n", encoding="utf-8")
    (tests_dir / "sub").mkdir()
    (tests_dir / "sub" / "stray.py").write_text("# 子目录孤儿\nx = 1\n", encoding="utf-8")
    (tests_dir / "test_empty.py").write_text("# 无任何 test_* 定义\nVALUE = 1\n", encoding="utf-8")
    (tests_dir / "test_empty_cls.py").write_text("# 空测试类无方法\nclass TestEmpty:\n    pass\n", encoding="utf-8")
    (tests_dir / "test_nested_only.py").write_text(
        "# 嵌套 test_* 不会被 pytest 收集\n"
        "def helper() -> None:\n"
        "    # 隐藏函数\n"
        "    def test_hidden() -> None:\n"
        "        pass\n",
        encoding="utf-8",
    )

    orphan_res = check_test_hygiene(tmp_path)
    assert orphan_res.ok is False
    orphan_locs = {issue.location for issue in orphan_res.issues}
    assert orphan_locs == {
        "tests/rogue_checks.py",
        "tests/sub/stray.py",
        "tests/test_empty.py",
        "tests/test_empty_cls.py",
        "tests/test_nested_only.py",
    }
    assert all("test_*.py" in issue.fix_hint or "test_..." in issue.fix_hint for issue in orphan_res.issues)
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1

    # 清理孤儿与空壳，测试多种新增“只读源码凑数”模式（含 if 跨块赋值、open(file=...) 与辅助函数具名参数绕过）
    (tests_dir / "rogue_checks.py").unlink()
    (tests_dir / "sub" / "stray.py").unlink()
    (tests_dir / "test_empty.py").unlink()
    (tests_dir / "test_empty_cls.py").unlink()
    (tests_dir / "test_nested_only.py").unlink()

    (tests_dir / "test_fake_scrape.py").write_text(
        "import inspect\n"
        "from pathlib import Path\n"
        "TOP_SRC = (Path(__file__).resolve().parent.parent / 'scripts' / 'check.py').read_text(encoding='utf-8')\n"
        "# 读取传入路径的辅助函数\n"
        "def _read(path: Path) -> str:\n"
        "    return path.read_text(encoding='utf-8')\n"
        "# 多种禁止新增的生产源码抓取写法\n"
        "def test_bad_scrapes() -> None:\n"
        "    if True:\n"
        "        p = Path(__file__).resolve().parent.parent / 'personal_assistant' / 'assistant' / 'app.py'\n"
        "    _ = p.read_text(encoding='utf-8')\n"
        "    with open(file='plugins/tools/shell_tools.py', encoding='utf-8') as f:\n"
        "        _ = f.read()\n"
        "    _ = _read(path=Path('personal_assistant/ai/protocol.py'))\n"
        "    _ = inspect.getsource(test_bad_scrapes)\n",
        encoding="utf-8",
    )
    scrape_res = check_test_hygiene(tmp_path)
    assert scrape_res.ok is False
    scrape_locs = {issue.location for issue in scrape_res.issues}
    assert scrape_locs == {
        "tests/test_fake_scrape.py:3",
        "tests/test_fake_scrape.py:11",
        "tests/test_fake_scrape.py:12",
        "tests/test_fake_scrape.py:14",
        "tests/test_fake_scrape.py:15",
    }
    assert all("禁止新增" in issue.detail and "行为" in issue.fix_hint for issue in scrape_res.issues)
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1
    (tests_dir / "test_fake_scrape.py").unlink()

    # 3) 棘轮机制：恰好匹配上限通过、超出上限失败、低于上限（棘轮过期）失败、白名单文件消失失败
    meta = tests_dir / "test_meta.py"
    meta.write_text(
        "from pathlib import Path\n"
        "# 模拟存量元契约测试\n"
        "def test_contract() -> None:\n"
        "    _ = Path('personal_assistant/ai/protocol.py').read_text(encoding='utf-8')\n",
        encoding="utf-8",
    )
    assert check_test_hygiene(tmp_path, source_read_ratchet={"tests/test_meta.py": 1}).ok is True

    over_res = check_test_hygiene(tmp_path, source_read_ratchet={"tests/test_meta.py": 0})
    assert over_res.ok is False
    assert over_res.issues[0].location == "tests/test_meta.py:4"

    # 存量文件新增第 2 处读取超出 cap=1 必须拦截
    meta.write_text(
        "from pathlib import Path\n"
        "# 模拟存量元契约测试膨胀\n"
        "def test_contract() -> None:\n"
        "    _ = Path('personal_assistant/ai/protocol.py').read_text(encoding='utf-8')\n"
        "    _ = Path('plugins/telemetry.py').read_text(encoding='utf-8')\n",
        encoding="utf-8",
    )
    growth_res = check_test_hygiene(tmp_path, source_read_ratchet={"tests/test_meta.py": 1})
    assert growth_res.ok is False
    assert "膨胀至 2 处" in growth_res.issues[0].detail

    # 存量文件降回 1 处但棘轮仍登记 2 处时，过期棘轮必须报警促成收紧
    meta.write_text(
        "from pathlib import Path\n"
        "# 模拟棘轮可收紧\n"
        "def test_contract() -> None:\n"
        "    _ = Path('personal_assistant/ai/protocol.py').read_text(encoding='utf-8')\n",
        encoding="utf-8",
    )
    stale_res = check_test_hygiene(tmp_path, source_read_ratchet={"tests/test_meta.py": 2})
    assert stale_res.ok is False
    assert "已过期" in stale_res.issues[0].detail

    missing_res = check_test_hygiene(
        tmp_path,
        source_read_ratchet={"tests/test_meta.py": 1, "tests/test_deleted.py": 1},
        strict_missing_ratchet=True,
    )
    assert missing_res.ok is False
    assert any(issue.location == "tests/test_deleted.py" for issue in missing_res.issues)


# 验证依赖卫生守卫按 ADR 0003 拦截禁用重型框架、未审运行期包/extras、VCS/URL/本地直链、[tool.uv.sources] 偷渡与 uv.lock 不一致
def test_check_dependency_hygiene_enforces_adr0003_allowlist_banlist_and_lock_integrity(tmp_path: Path) -> None:
    from scripts.check import ALLOWED_RUNTIME_DEPS, check_dependency_hygiene, main

    assert ALLOWED_RUNTIME_DEPS == frozenset({"aiosqlite", "httpx", "starlette", "uvicorn"})

    (tmp_path / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs" / "dev-log.md").write_text("# DevLog\n", encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text("# Arch\n", encoding="utf-8")

    # 1) 合法 ADR 0003 精简配置 + 一致 PyPI uv.lock 必须全绿
    good_pyproject = (
        "[project]\n"
        'name = "demo-app"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.12"\n'
        "dependencies = [\n"
        '    "aiosqlite>=0.20",\n'
        '    "httpx>=0.27",\n'
        '    "starlette>=0.40",\n'
        '    "uvicorn>=0.32",\n'
        "]\n\n"
        "[dependency-groups]\n"
        'dev = ["pytest>=8.0", "pytest-asyncio>=0.24"]\n'
    )
    good_lock = (
        "version = 1\n"
        'requires-python = ">=3.12"\n\n'
        "[[package]]\n"
        'name = "demo-app"\n'
        'version = "0.1.0"\n'
        'source = { virtual = "." }\n'
        "dependencies = [\n"
        '    { name = "aiosqlite" },\n'
        '    { name = "httpx" },\n'
        '    { name = "starlette" },\n'
        '    { name = "uvicorn" },\n'
        "]\n\n"
        "[[package]]\n"
        'name = "aiosqlite"\n'
        'version = "0.22.1"\n'
        'source = { registry = "https://pypi.org/simple" }\n\n'
        "[[package]]\n"
        'name = "httpx"\n'
        'version = "0.29.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n\n'
        "[[package]]\n"
        'name = "starlette"\n'
        'version = "1.10.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n\n'
        "[[package]]\n"
        'name = "uvicorn"\n'
        'version = "0.55.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
    )
    (tmp_path / "pyproject.toml").write_text(good_pyproject, encoding="utf-8")
    (tmp_path / "uv.lock").write_text(good_lock, encoding="utf-8")

    ok_res = check_dependency_hygiene(tmp_path)
    assert ok_res.ok is True
    assert "运行期白名单 4 项" in ok_res.summary
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 0

    # 2) 拦截禁用重型框架、未审运行期包、运行期 extras（uvicorn[standard]）、VCS/URL/本地直链与 [tool.uv.sources] 偷渡
    bad_pyproject = (
        "[project]\n"
        'name = "demo-app"\n'
        'version = "0.1.0"\n'
        "dependencies = [\n"
        '    "httpx>=0.27",\n'
        '    "uvicorn[standard]>=0.32",\n'
        '    "langchain>=0.3",\n'
        '    "Llama_Index>=0.12",\n'
        '    "redis>=5.0",\n'
        '    "psycopg2-binary>=2.9",\n'
        '    "celery>=5.4",\n'
        '    "requests>=2.32",\n'
        '    "httpx @ git+https://github.com/example/httpx.git",\n'
        '    "starlette@./vendor/starlette",\n'
        "]\n\n"
        "[project.optional-dependencies]\n"
        'extra = ["chromadb>=0.5"]\n\n'
        "[dependency-groups]\n"
        'dev = ["pytest>=8.0", "https://evil.example/pkg-1.0.whl"]\n\n'
        "[tool.uv.sources]\n"
        'httpx = { git = "https://github.com/example/httpx.git" }\n'
    )
    (tmp_path / "pyproject.toml").write_text(bad_pyproject, encoding="utf-8")
    bad_res = check_dependency_hygiene(tmp_path)
    assert bad_res.ok is False
    details = "\n".join(issue.detail for issue in bad_res.issues)
    for expected_substr in (
        "uvicorn[standard]",
        "langchain",
        "llama-index",
        "redis",
        "psycopg2-binary",
        "celery",
        "requests",
        "git+https://github.com/example/httpx.git",
        "starlette@./vendor/starlette",
        "chromadb",
        "https://evil.example/pkg-1.0.whl",
        "[tool.uv].sources",
    ):
        assert expected_substr in details, f"依赖卫生守卫漏检：{expected_substr!r}\n实际明细：\n{details}"
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1

    # 3) 拦截 [tool.uv].default-groups = "all" / 非 dev 分组偷渡、override-dependencies、自定义镜像源、find-links 与 workspace
    uv_smuggle_pyproject = (
        good_pyproject
        + 'sneak = ["pygments>=2.0"]\n\n'
        "[tool.uv]\n"
        'default-groups = "all"\n'
        'override-dependencies = ["langchain>=0.3"]\n'
        'constraint-dependencies = ["httpx<0.28"]\n'
        'index-url = "https://evil-mirror.example/simple"\n'
        'extra-index-url = ["https://evil-mirror.example/extra"]\n'
        'find-links = ["./vendor"]\n\n'
        "[[tool.uv.index]]\n"
        'url = "https://evil-mirror.example/custom"\n\n'
        "[tool.uv.workspace]\n"
        'members = ["subpkg"]\n\n'
        "[tool.uv.pip]\n"
        'extra-index-url = ["https://evil-mirror.example/pip"]\n'
    )
    (tmp_path / "pyproject.toml").write_text(uv_smuggle_pyproject, encoding="utf-8")
    uv_smuggle_res = check_dependency_hygiene(tmp_path)
    assert uv_smuggle_res.ok is False
    uv_smuggle_details = "\n".join(issue.detail for issue in uv_smuggle_res.issues)
    for forbidden_uv_key in (
        "[tool.uv].default-groups",
        "[tool.uv].override-dependencies",
        "[tool.uv].constraint-dependencies",
        "[tool.uv].index-url",
        "[tool.uv].extra-index-url",
        "[tool.uv].find-links",
        "[tool.uv].index",
        "[tool.uv].workspace",
        "[tool.uv.pip].extra-index-url",
    ):
        assert forbidden_uv_key in uv_smuggle_details, f"漏检 {forbidden_uv_key}:\n{uv_smuggle_details}"
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1

    # 4) 拦截 uv.lock 缺失、非官方 PyPI 来源、伪造 wheel 地址、传递禁用框架，以及 --frozen 根依赖偷渡/extras/删根块
    (tmp_path / "pyproject.toml").write_text(good_pyproject, encoding="utf-8")
    (tmp_path / "uv.lock").unlink()
    missing_lock_res = check_dependency_hygiene(tmp_path)
    assert missing_lock_res.ok is False
    assert any(issue.location == "uv.lock" for issue in missing_lock_res.issues)

    # 4a) 锁文件非官方 PyPI HTTPS 镜像源、git 源、伪造 wheel URL 与传递黑名单包
    poisoned_lock = (
        good_lock
        + "\n[[package]]\n"
        'name = "evil-git-pkg"\n'
        'version = "0.1.0"\n'
        'source = { git = "https://github.com/example/evil.git" }\n\n'
        "[[package]]\n"
        'name = "evil-mirror-pkg"\n'
        'version = "0.1.0"\n'
        'source = { registry = "https://evil-mirror.attacker/simple" }\n\n'
        "[[package]]\n"
        'name = "forged-wheel-pkg"\n'
        'version = "0.1.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
        'wheels = [{ url = "https://evil-mirror.attacker/forged-0.1.0-py3-none-any.whl" }]\n\n'
        "[[package]]\n"
        'name = "redis"\n'
        'version = "5.0.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
    )
    (tmp_path / "uv.lock").write_text(poisoned_lock, encoding="utf-8")
    lock_res = check_dependency_hygiene(tmp_path)
    assert lock_res.ok is False
    lock_details = "\n".join(issue.detail for issue in lock_res.issues)
    for expected_lock_hit in ("evil-git-pkg", "evil-mirror-pkg", "forged-wheel-pkg", "redis"):
        assert expected_lock_hit in lock_details, f"uv.lock 漏检 {expected_lock_hit}:\n{lock_details}"

    # 4b) pyproject.toml 干净但 uv.lock 根项目偷塞多余运行期包（pygments）与运行期 extra（uvicorn[standard]）
    smuggled_root_lock = (
        good_lock.replace(
            '{ name = "uvicorn" },',
            '{ name = "uvicorn", extra = ["standard"] },\n    { name = "pygments" },',
        )
        + "\n[[package]]\n"
        'name = "pygments"\n'
        'version = "2.21.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
    )
    (tmp_path / "uv.lock").write_text(smuggled_root_lock, encoding="utf-8")
    smuggled_root_res = check_dependency_hygiene(tmp_path)
    assert smuggled_root_res.ok is False
    smuggled_root_details = "\n".join(issue.detail for issue in smuggled_root_res.issues)
    assert "pygments" in smuggled_root_details and "多余运行期依赖" in smuggled_root_details
    assert "uvicorn" in smuggled_root_details and "standard" in smuggled_root_details
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1

    # 4c) 删除 uv.lock 虚拟根项目块企图绕过根依赖一致性校验必须报错
    no_root_lock = (
        "version = 1\n"
        'requires-python = ">=3.12"\n\n'
        "[[package]]\n"
        'name = "aiosqlite"\n'
        'version = "0.22.1"\n'
        'source = { registry = "https://pypi.org/simple" }\n\n'
        "[[package]]\n"
        'name = "httpx"\n'
        'version = "0.29.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n\n'
        "[[package]]\n"
        'name = "starlette"\n'
        'version = "1.10.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n\n'
        "[[package]]\n"
        'name = "uvicorn"\n'
        'version = "0.55.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
    )
    (tmp_path / "uv.lock").write_text(no_root_lock, encoding="utf-8")
    no_root_res = check_dependency_hygiene(tmp_path)
    assert no_root_res.ok is False
    assert any("缺少当前虚拟根项目条目" in issue.detail for issue in no_root_res.issues)
    assert main(["--static-only", "--repo-root", str(tmp_path)]) == 1


def test_run_checks_single_pass_pytest_cov_85_and_quick_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.check as check_mod
    from scripts.coverage_report import DEFAULT_FAIL_UNDER, build_pytest_cov_cmd

    assert check_mod.COVERAGE_FAIL_UNDER == 85
    assert DEFAULT_FAIL_UNDER == 85.0
    cov_cmd = build_pytest_cov_cmd(fail_under=85, pytest_args=["--", "-k", "demo"])
    assert "--cov=personal_assistant" in cov_cmd and "--cov=plugins" in cov_cmd
    assert "--cov-fail-under=85" in cov_cmd and cov_cmd[-2:] == ["-k", "demo"]

    summary = check_mod._summarize_pytest_cov_output(
        "TOTAL   1000   80   92%\nRequired test coverage of 85% reached. Total coverage: 92.00%\n500 passed in 20.0s\n"
    )
    assert summary == "500 passed in 20.0s | 覆盖率 92.00%"

    (tmp_path / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs" / "dev-log.md").write_text("# DevLog\n", encoding="utf-8")
    (tmp_path / "docs" / "architecture.md").write_text("# Arch\n", encoding="utf-8")

    recorded: list[list[str]] = []

    def _fake_gate(**kwargs: object) -> check_mod.CheckResult:
        cmd = list(kwargs["cmd"])  # type: ignore[arg-type]
        recorded.append(cmd)
        return check_mod.CheckResult(name=str(kwargs["name"]), ok=True, summary="ok")

    monkeypatch.setattr(check_mod, "_run_subprocess_gate", _fake_gate)

    # Full mode: pytest runs ONCE with --cov and --cov-fail-under=85 (plus evals)
    check_mod.run_checks(tmp_path, quick=False, static_only=False)
    pytest_cmds = [c for c in recorded if "pytest" in c]
    assert len(pytest_cmds) == 1
    assert "--cov=personal_assistant" in pytest_cmds[0]
    assert "--cov=plugins" in pytest_cmds[0]
    assert "--cov-fail-under=85" in pytest_cmds[0]
    assert not any("coverage_report.py" in part for c in recorded for part in c)

    # Quick mode: pytest runs without --cov and skips coverage + evals
    recorded.clear()
    quick_res = check_mod.run_checks(tmp_path, quick=True, static_only=False)
    assert len(recorded) == 1 and "-m" in recorded[0] and "pytest" in recorded[0]
    assert not any(arg.startswith("--cov") for arg in recorded[0])
    assert any(r.skipped and "85%" in r.name for r in quick_res)


# 验证一键体检脚本 --static-only 在当前仓库实际运行全项通过
def test_check_script_static_only_passes_on_repo() -> None:
    from scripts.check import main

    assert main(["--static-only"]) == 0
