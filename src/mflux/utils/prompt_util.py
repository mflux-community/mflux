import logging
import os
import select
import sys
from argparse import Namespace
from pathlib import Path

from mflux.callbacks.shutdown_state import ShutdownState
from mflux.utils.exceptions import PromptFileReadError

logger = logging.getLogger(__name__)


class PromptUtil:
    @staticmethod
    def read_prompt(args: Namespace) -> str:
        ShutdownState.raise_if_requested()
        # Handle stdin input when prompt is "-"
        if args.prompt == "-":
            try:
                content = PromptUtil._read_stdin().strip()
                if not content:
                    raise PromptFileReadError("No prompt provided via stdin")
                logger.info("Using prompt from stdin")
                return content
            except (IOError, OSError, KeyboardInterrupt) as e:
                raise PromptFileReadError(f"Error reading from stdin: {e}")

        # Handle prompt file
        if args.prompt_file is not None:
            prompt = PromptUtil._read_prompt_file(args.prompt_file)
            return prompt

        # Return regular prompt
        return args.prompt

    @staticmethod
    def read_negative_prompt(args: Namespace) -> str:
        # Return negative prompt or empty string if not provided
        return getattr(args, "negative_prompt", "")

    @staticmethod
    def _read_stdin() -> str:
        ShutdownState.raise_if_requested()
        if not ShutdownState.is_active():
            return sys.stdin.read()
        try:
            fd = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError):
            return sys.stdin.read()

        # Poll with short timeouts so SIGTERM cancels a blocking pipe/terminal read promptly.
        chunks: list[bytes] = []
        while True:
            ShutdownState.raise_if_requested()
            try:
                ready, _, _ = select.select([fd], [], [], 0.1)
            except InterruptedError:
                continue
            except (OSError, ValueError):
                return sys.stdin.read()
            if not ready:
                continue
            try:
                chunk = os.read(fd, 65536)
            except InterruptedError:
                continue
            if not chunk:
                break
            chunks.append(chunk)
        ShutdownState.raise_if_requested()
        encoding = getattr(sys.stdin, "encoding", None) or "utf-8"
        errors = getattr(sys.stdin, "errors", None) or "strict"
        text = b"".join(chunks).decode(encoding, errors=errors)
        # Match TextIOWrapper default universal-newline translation (CRLF / CR -> LF).
        return text.replace("\r\n", "\n").replace("\r", "\n")

    @staticmethod
    def _read_prompt_file(prompt_file_path: Path) -> str:
        # Check if file exists
        if not prompt_file_path.exists():
            raise PromptFileReadError(f"Prompt file does not exist: {prompt_file_path}")

        try:
            with open(prompt_file_path, "rt") as f:
                content: str = f.read().strip()

            # Validate content
            if not content:
                raise PromptFileReadError(f"Prompt file is empty: {prompt_file_path}")

            logger.info(f"Using prompt from file: {prompt_file_path}")
            return content
        except (IOError, OSError) as e:
            raise PromptFileReadError(f"Error reading prompt file '{prompt_file_path}': {e}")
