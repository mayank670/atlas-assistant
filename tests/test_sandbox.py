import pytest

from assistant.sandbox import SandboxPolicy


@pytest.fixture
def sb(runtime):
    return runtime.sandbox


def test_result_and_stdout(sb):
    r = sb.run_code("print('hi')\ndef run(p):\n    return {'sum': p['a'] + p['b']}", {"a": 2, "b": 3})
    assert r.ok, r.error
    assert r.result == {"sum": 5} and r.stdout == "hi"


def test_result_variable(sb):
    r = sb.run_code("import math\nRESULT = math.factorial(10)")
    assert r.ok and r.result == 3628800


def test_exception_is_reported(sb):
    r = sb.run_code("1/0")
    assert not r.ok and "ZeroDivisionError" in r.error


@pytest.mark.parametrize("code,needle", [
    ("import socket\nsocket.create_connection(('example.com', 80))", "network"),
    ("import urllib.request\nurllib.request.urlopen('http://example.com')", "network"),
    ("import subprocess\nsubprocess.run(['whoami'])", "not permitted"),
    ("import os\nos.system('echo pwned')", "not permitted"),
    ("open('../escape.txt', 'w').write('x')", "denied"),
    ("import os\nos.listdir('/')", "denied"),
    ("import ctypes\nctypes.CDLL('kernel32')", "not permitted"),
])
def test_policy_blocks(sb, code, needle):
    r = sb.run_code(code)
    assert not r.ok
    assert needle in r.error, r.error


def test_reading_outside_is_blocked(sb, settings):
    secret = settings.data_dir / "secret.txt"
    secret.write_text("top secret")
    r = sb.run_code(f"RESULT = open(r'{secret}').read()")
    assert not r.ok and "denied" in r.error


def test_writing_inside_run_dir_allowed(sb):
    r = sb.run_code("open('out.txt','w').write('ok')\nRESULT = open('out.txt').read()")
    assert r.ok and r.result == "ok" and "out.txt" in r.files


def test_timeout(sb):
    r = sb.run_code("while True: pass", policy=SandboxPolicy(timeout=2))
    assert r.timed_out and not r.ok


def test_output_truncated(sb):
    r = sb.run_code("print('x' * 100000)", policy=SandboxPolicy(max_output=1000))
    assert r.ok and len(r.stdout) < 1100 and "truncated" in r.stdout


def test_no_environment_leak(sb, monkeypatch):
    monkeypatch.setenv("SUPER_SECRET_TOKEN", "abc123")
    r = sb.run_code("import os\nRESULT = os.environ.get('SUPER_SECRET_TOKEN')")
    assert r.ok and r.result is None


def test_benign_stdlib_still_works(sb):
    code = ("import shutil, tempfile, json, csv, io, datetime, statistics, re, uuid, hashlib\n"
            "RESULT = statistics.mean([1, 2, 3])")
    r = sb.run_code(code)
    assert r.ok and r.result == 2, r.error


def test_memory_limit_enforced(sb):
    r = sb.run_code("x = bytearray(600 * 1024 * 1024)\nRESULT = len(x)",
                    policy=SandboxPolicy(memory_mb=128, timeout=20))
    assert not r.ok and r.result is None
