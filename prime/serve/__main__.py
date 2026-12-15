"""Allow `python3 -m prime.serve` cleanly without RuntimeWarning."""

from prime.serve.daemon import main

if __name__ == "__main__":
    raise SystemExit(main())
