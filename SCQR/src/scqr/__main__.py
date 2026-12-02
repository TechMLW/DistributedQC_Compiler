"""``python -m scqr`` entry point."""

import sys

from scqr.cli import main

# The guard matters: validation runs large simulations in a "spawn" child process, which re-imports
# the parent's __main__ module; without it every child would re-run the whole CLI command.
if __name__ == "__main__":
    sys.exit(main())
