from flymaze.cli import build_parser


def test_cli_exposes_only_supported_ppo_workflows() -> None:
    parser = build_parser()
    subparsers_action = next(
        action for action in parser._actions if getattr(action, "choices", None)
    )
    assert set(subparsers_action.choices) == {
        "doctor",
        "train-ppo",
        "train-multitask-ppo",
        "evaluate-ppo",
        "visualize-ppo",
    }


def test_cli_override_values_are_optional_until_config_resolution() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--config",
            "configs/ppo.toml",
            "--output-directory",
            "artifacts/test",
            "--seed",
            "9",
        ]
    )
    assert args.seed == 9
    assert args.n_envs is None


def test_both_commands_save_complete_reports_and_print_concise_summaries(
    tmp_path, monkeypatch, capsys
):
    import json

    from flymaze import cli
    from flymaze.maps import TRAIN_L_LEFT
    from flymaze.scoring import EpisodeScorer

    monkeypatch.chdir(tmp_path)
    scorer = EpisodeScorer(TRAIN_L_LEFT.topology, (0, 0), 0)
    scorer.observe((1, 0), 0, True)
    episode = {
        "map_id": "train_l_left",
        "seed": 1,
        "fallen": False,
        "scorecard": scorer.report("manual_stop"),
    }
    monkeypatch.setattr(cli, "run_visual_review", lambda **kw: episode)
    args = build_parser().parse_args(["visualize-ppo", "--model-path", "model.zip"])
    args.handler(args)
    args.handler(args)
    reports = list(tmp_path.glob("artifacts/reports/*.json"))
    assert len(reports) == 2
    assert all(json.loads(p.read_text()) == episode for p in reports)
    shown = capsys.readouterr().out
    assert "人工中止" in shown and "不計分" in shown and "碰牆：1 次" in shown  # noqa: RUF001
    assert "規則" not in shown and '"scorecard"' not in shown and "null" not in shown
    assert shown.count("是否翻覆：否") == 2  # noqa: RUF001

    episodes = [
        dict(
            episode, seed=i, fallen=status in {"success", "fallen"},
            scorecard=scorer.report(status),
        )
        for i, status in enumerate(("success", "fallen", "timeout"))
    ]
    batch = {"map_id": "train_l_left", "results": episodes, "mean_score": 55.0}
    monkeypatch.setattr(cli.PPO, "load", lambda *a, **kw: object())
    monkeypatch.setattr(cli, "evaluate_agent", lambda *a, **kw: batch)
    (tmp_path / "model.zip").write_bytes(b"example")
    args = build_parser().parse_args(
        [
            "evaluate-ppo",
            "--map-id",
            "train_l_left",
            "--model-path",
            "model.zip",
            "--seeds",
            "0",
            "1",
            "2",
            "--output",
            "my/run.json",
        ]
    )
    args.handler(args)
    assert json.loads((tmp_path / "my/run.json").read_text())["results"] == episodes
    shown = capsys.readouterr().out
    assert all(s in shown for s in ("成功", "翻覆", "逾時", "等級", "60/60", "進度分", "完整 JSON"))
    assert shown.count("自轉：") == 3 and "null" not in shown  # noqa: RUF001
    # Success and fall can be true in the same decision; show the independent flag.
    assert shown.count("是否翻覆：是") == 2  # noqa: RUF001
    assert shown.count("是否翻覆：否") == 1  # noqa: RUF001
