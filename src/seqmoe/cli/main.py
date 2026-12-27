"""Entry point of the SeqMoE interactive console.

Run it with `seqmoe` or `python -m seqmoe`. A setup wizard collects every option, then the model
is loaded and one of three modes starts:

  * Chat: a multi-turn conversation.
  * Dataset: replays the prompts of an evaluation set.
  * API: an OpenAI-compatible server for agent frameworks.

Each request is reported with its prefill and decoding lengths, decoding throughput, expert hit
rate, predictor recall and GPU memory. The averages are printed on exit.
"""
import importlib.util
import os
import sys

# Put the environment's own tools on PATH, e.g. ninja for the JIT-compiled extensions.
_bin = os.path.dirname(sys.executable)
if _bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")

# Disable prompt_toolkit's cursor position requests, which cause warnings on slow terminals.
os.environ.setdefault("PROMPT_TOOLKIT_NO_CPR", "1")


def _reexec_optimized():
    """Restart the interpreter with -O to disable asserts.

    PYTHONOPTIMIZE passes the setting on to the session process, and _SEQMOE_REEXEC prevents a
    restart loop.
    """
    if sys.flags.optimize == 0 and not os.environ.get("_SEQMOE_REEXEC"):
        os.environ["PYTHONOPTIMIZE"] = "1"
        os.environ["_SEQMOE_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable, "-O", "-m", "seqmoe", *sys.argv[1:]])


def _check_deps() -> bool:
    """Check that the required packages and an interactive terminal are available."""
    missing = [m for m in ("rich", "prompt_toolkit", "torch", "transformers", "mamba_ssm")
               if importlib.util.find_spec(m) is None]
    if missing:
        print(f"SeqMoE demo: missing Python packages: {', '.join(missing)}", file=sys.stderr)
        print(f"  interpreter: {sys.executable}", file=sys.stderr)
        print("  activate the inference env (e.g. `conda activate seqmoe`), or install them.", file=sys.stderr)
        return False
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("SeqMoE demo: needs an interactive terminal.", file=sys.stderr)
        return False
    return True


def main() -> int:
    _reexec_optimized()
    if not _check_deps():
        return 1

    # Child process started by session.run_session().
    if len(sys.argv) == 4 and sys.argv[1] == "--session":
        from seqmoe.cli.session import session_main
        return session_main(sys.argv[2], sys.argv[3])

    from rich.text import Text
    from seqmoe.cli.theme import console, MUTED
    from seqmoe.cli.banner import show_welcome
    from seqmoe.cli.widgets import press_enter
    from seqmoe.cli.wizard import run_wizard

    try:
        show_welcome()
        press_enter()
        cfg = run_wizard()
    except KeyboardInterrupt:
        cfg = None
    if cfg is None:
        console.print(Text("  Bye.", style=MUTED))
        return 0

    from seqmoe.cli.session import run_session
    return run_session(cfg)
