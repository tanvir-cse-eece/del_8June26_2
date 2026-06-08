from __future__ import annotations

import argparse

from realrf.fetch import fetch_main, verify_main


def main() -> int:
    parser = argparse.ArgumentParser(prog="realrf")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("fetch")
    subparsers.add_parser("verify")
    args, remainder = parser.parse_known_args()
    if args.command == "fetch":
        return fetch_main(remainder)
    if args.command == "verify":
        return verify_main(remainder)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
