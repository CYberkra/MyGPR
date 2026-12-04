"""Console entry point shipped beside the frozen MyGPR GUI."""
import sys
from io import TextIOWrapper

from cli_batch import main


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
