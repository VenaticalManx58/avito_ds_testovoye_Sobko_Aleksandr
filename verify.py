"""Независимая сверка answer.csv с исходными parquet, без индексов модели."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import duckdb


ITEMS = re.compile(r"(?:-?[0-9]+(?: -?[0-9]+){0,9})?")


def load_answer(db, path):
    """Читаем по одной физической строке, сохраняя request_id как строку."""
    digest = hashlib.sha256()
    db.execute("CREATE TEMP TABLE pred(request_id VARCHAR, ids BIGINT[])")
    keys, values = [], []

    def flush():
        if keys:
            db.execute(
                "INSERT INTO pred SELECT unnest(?::VARCHAR[]), unnest(?::BIGINT[][])",
                [keys, values],
            )
            keys.clear()
            values.clear()

    with path.open("rb") as f:
        header = f.readline()
        digest.update(header)
        if header not in (b"request_id,item_ids\n", b"request_id,item_ids\r\n"):
            raise ValueError("Неверный заголовок CSV")
        for line, raw in enumerate(f, 2):
            digest.update(raw)
            row = next(csv.reader([raw.decode("utf-8")], strict=True))
            if len(row) != 2 or not row[0] or not ITEMS.fullmatch(row[1]):
                raise ValueError(f"Строка {line}: нарушен формат или больше 10 позиций")
            ids = [int(x) for x in row[1].split()]
            if len(set(ids)) != len(ids) or " ".join(map(str, ids)) != row[1]:
                raise ValueError(f"Строка {line}: повтор или изменённая запись item_id")
            keys.append(row[0])
            values.append(ids)
            if len(keys) >= 32768:
                flush()
        flush()
    return digest.hexdigest()


def verify(data, answer, requests="requests.parquet", cut_us=0):
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        db.read_parquet(str(data / requests)).create_view("req")
        db.read_parquet(str(data / "catalog.parquet")).create_view("cat")
        db.read_parquet(str(data / "history.parquet")).create_view("hist")
        sha = load_answer(db, answer)

        def check(sql, message):
            result = db.execute(sql).fetchone()
            if result is not None:
                raise ValueError(f"{message}. Пример ошибки {result}")

        check(
            """SELECT count(*), count(DISTINCT item_id) FROM cat
                 HAVING count(*) <> count(DISTINCT item_id)""",
            "Повтор или пропуск item_id в каталоге",
        )
        db.execute("""
            CREATE TEMP TABLE q AS
            SELECT request_id::VARCHAR AS request_id, user_id, anchor_item_id,
                   microcat_id, region_id
            FROM req LEFT JOIN cat ON anchor_item_id = item_id
        """)
        check(
            """SELECT request_id FROM q WHERE request_id IS NULL OR user_id IS NULL
                 OR microcat_id IS NULL OR region_id IS NULL LIMIT 1""",
            "Нет ключа запроса или группы опоры в каталоге",
        )
        for table in ("q", "pred"):
            check(
                f"SELECT request_id FROM {table} GROUP BY 1 HAVING count(*) > 1 LIMIT 1",
                f"Повтор request_id в {table}",
            )
        check(
            """SELECT q.request_id, p.request_id FROM q FULL JOIN pred p USING (request_id)
                 WHERE q.request_id IS NULL OR p.request_id IS NULL LIMIT 1""",
            "Лишний или пропущенный запрос",
        )

        db.execute(
            """
            CREATE TEMP TABLE blocked AS
            SELECT DISTINCT user_id, item_id FROM hist SEMI JOIN q USING (user_id)
            WHERE event_type = 'first_text_message' AND event_time_offset_us < ?
        """,
            [cut_us],
        )
        check(
            """
            WITH rec AS (SELECT request_id, unnest(ids) AS item_id FROM pred)
            SELECT request_id, rec.item_id, q.anchor_item_id, b.item_id AS already_messaged
            FROM rec JOIN q USING (request_id)
            LEFT JOIN cat c ON c.item_id = rec.item_id
            LEFT JOIN blocked b ON b.user_id = q.user_id AND b.item_id = rec.item_id
            WHERE c.item_id IS NULL OR c.microcat_id IS DISTINCT FROM q.microcat_id
               OR c.region_id IS DISTINCT FROM q.region_id OR rec.item_id = q.anchor_item_id
               OR b.item_id IS NOT NULL LIMIT 1
        """,
            "В выдаче есть недопустимое объявление",
        )

        # У покупателя может быть сообщение по самой опоре. Вычитаем её только один раз.
        check(
            """
            WITH sizes AS (
                SELECT microcat_id, region_id, count(*) AS n FROM cat GROUP BY 1, 2
            ), bans AS (
                SELECT user_id, microcat_id, region_id, count(*) AS n_banned
                FROM blocked JOIN cat USING (item_id) GROUP BY 1, 2, 3
            )
            SELECT request_id, len(ids) AS actual,
                   least(10, n - coalesce(n_banned, 0)
                          - CASE WHEN a.item_id IS NULL THEN 1 ELSE 0 END) AS expected
            FROM q JOIN pred USING (request_id) JOIN sizes USING (microcat_id, region_id)
            LEFT JOIN bans USING (user_id, microcat_id, region_id)
            LEFT JOIN blocked a ON a.user_id = q.user_id AND a.item_id = q.anchor_item_id
            WHERE actual <> expected LIMIT 1
        """,
            "Неверная длина выдачи",
        )
        lengths = dict(
            db.execute("SELECT len(ids), count(*) FROM pred GROUP BY 1 ORDER BY 1").fetchall()
        )
        return {
            "status": "ok",
            "requests_file": Path(requests).name,
            "cut_us": cut_us,
            "rows": sum(lengths.values()),
            "items": sum(k * n for k, n in lengths.items()),
            "lengths": lengths,
            "bytes": answer.stat().st_size,
            "sha256": sha,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--requests", default="requests.parquet")
    parser.add_argument("--cut-us", type=int, default=0, help="История строго до T, мкс")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(args.data, args.answer, args.requests, args.cut_us), indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8")
    print(report)
