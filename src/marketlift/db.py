"""DuckDB analytical layer: build tables from Parquet and run the SQL scripts."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from marketlift.config import Settings


class AnalyticsDB:
    """Thin wrapper around a DuckDB file so SQL stays in .sql files, not strings."""

    def __init__(self, settings: Settings, read_only: bool = False):
        self.settings = settings
        self.path = settings.paths.resolve(settings.data.db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path), read_only=read_only)

    def run_script(self, path: Path) -> None:
        sql = Path(path).read_text()
        self.con.execute(sql)

    def build(self) -> list[str]:
        """Execute every SQL script in sql/ in filename order."""
        sql_dir = self.settings.paths.resolve("sql")
        executed = []
        for path in sorted(sql_dir.glob("*.sql")):
            self.run_script(path)
            executed.append(path.name)
        return executed

    def query(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()

    def export(self, sql: str, name: str, fmt: str = "csv") -> Path:
        """Materialise a query to reports/tables (csv) and/or Parquet."""
        df = self.query(sql)
        if fmt == "csv":
            out = self.settings.paths.resolve(self.settings.paths.tables_dir) / f"{name}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
        elif fmt == "parquet":
            out = self.settings.paths.resolve("data/processed") / f"{name}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
        else:
            raise ValueError(fmt)
        return out

    def close(self) -> None:
        self.con.close()
