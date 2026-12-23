from types import SimpleNamespace

from assistant import cli


def make_bot(runtime):
    return SimpleNamespace(runtime=runtime, tools=[])


def test_commands_report_usage_instead_of_failing(runtime, capsys):
    bot = make_bot(runtime)
    assert cli.handle_command("/forget", bot, "t", False) == (True, "t", False)
    assert cli.handle_command("/ingest", bot, "t", False)[0]
    assert cli.handle_command("/thread work", bot, "t", False)[1] == "work"
    assert cli.handle_command("/verbose", bot, "t", False)[2] is True
    assert cli.handle_command("/quit", bot, "t", False)[0] is False


def test_missing_file_raises_for_repl_to_catch(runtime):
    import pytest

    with pytest.raises(FileNotFoundError):
        cli.handle_command("/ingest D:/definitely/not/here.pdf", make_bot(runtime), "t", False)
