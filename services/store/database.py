"""Small DB-API bridge for local SQLite and Heroku Postgres.

Application queries use parameters exclusively. SQL translation applies only to
our fixed schema/queries; user text is never interpolated into SQL.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping


class Row(Mapping):
    def __init__(self, values: dict):
        self.values = values

    def __getitem__(self, key):
        return tuple(self.values.values())[key] if isinstance(key, int) else self.values[key]

    def __iter__(self):
        return iter(self.values)

    def __len__(self):
        return len(self.values)


class Cursor:
    def __init__(self, cursor):
        self.cursor = cursor
        self.rowcount = cursor.rowcount

    def fetchone(self):
        row = self.cursor.fetchone()
        return Row(row) if isinstance(row, dict) else row

    def fetchall(self):
        return [Row(row) if isinstance(row, dict) else row for row in self.cursor.fetchall()]

    def __iter__(self):
        return iter(self.fetchall())


class Database:
    def __init__(self, target):
        self.target = str(target)
        self.dialect = (
            "postgres" if str(target).startswith(("postgres://", "postgresql://")) else "sqlite"
        )
        self._transactions = []
        if self.dialect == "postgres":
            import psycopg
            from psycopg.rows import dict_row

            self.connection = psycopg.connect(
                str(target),
                autocommit=True,
                row_factory=dict_row,
                connect_timeout=15,
                client_encoding="utf8",
            )
        else:
            self.connection = sqlite3.connect(str(target), check_same_thread=False, timeout=15)
            self.connection.row_factory = sqlite3.Row

    def execute(self, sql: str, parameters=()):
        if self.dialect == "postgres":
            if self.connection.closed:
                import psycopg
                from psycopg.rows import dict_row

                self.connection = psycopg.connect(
                    self.target,
                    autocommit=True,
                    row_factory=dict_row,
                    connect_timeout=15,
                    client_encoding="utf8",
                )
            if sql.startswith("PRAGMA") or sql == "BEGIN IMMEDIATE":
                sql = "SELECT 1"
            sql = re.sub(r"\bwindow\b", '"window"', sql)
            sql = sql.replace("?", "%s")
        return Cursor(self.connection.execute(sql, parameters))

    def executescript(self, sql: str):
        if self.dialect == "postgres":
            sql = sql.replace("id INTEGER PRIMARY KEY", "id BIGSERIAL PRIMARY KEY")
            sql = sql.replace(" REAL", " DOUBLE PRECISION")
            sql = sql.replace("DEFAULT CURRENT_TIMESTAMP", "DEFAULT (CURRENT_TIMESTAMP::text)")
            for statement in sql.split(";"):
                if statement.strip():
                    self.execute(statement)
        else:
            self.connection.executescript(sql)

    def __enter__(self):
        if self.dialect == "postgres":
            transaction = self.connection.transaction()
            transaction.__enter__()
            self._transactions.append(transaction)
        else:
            self.connection.__enter__()
        return self

    def __exit__(self, *args):
        if self.dialect == "postgres":
            return self._transactions.pop().__exit__(*args)
        return self.connection.__exit__(*args)

    def close(self):
        self.connection.close()

    def backup(self, target):
        if self.dialect != "sqlite":
            raise ValueError("Use Heroku pg:backups for the production Postgres database")
        self.connection.backup(target)
