"""Administrative commands for local use and Heroku one-off dynos."""

from __future__ import annotations

import argparse
import json

from services.rag.runtime import get_index
from services.runtime_settings import runtime_settings
from services.store.application import ApplicationStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="Create or upgrade application/evidence tables")
    keys = commands.add_parser("create-key", help="Create a personal client key; shown once")
    keys.add_argument("--label", required=True)
    commands.add_parser("list-keys", help="List key IDs and labels, never secrets")
    revoke = commands.add_parser("revoke-key")
    revoke.add_argument("key_id")
    commands.add_parser("prune", help="Apply configured history retention")
    args = parser.parse_args()
    config = runtime_settings()
    store = ApplicationStore(config.database_path)
    try:
        if args.command == "migrate":
            index = get_index()
            print(
                json.dumps(
                    {
                        "status": "migrated",
                        "database": store.db.dialect,
                        "index": index.stats()["index"],
                    }
                )
            )
        elif args.command == "create-key":
            print(json.dumps(store.create_key(args.label)))
        elif args.command == "list-keys":
            print(json.dumps(store.list_keys()))
        elif args.command == "revoke-key":
            print(json.dumps({"revoked": store.revoke_key(args.key_id)}))
        else:
            print(json.dumps(store.prune(config.record_history_days)))
    finally:
        store.close()


if __name__ == "__main__":
    main()
