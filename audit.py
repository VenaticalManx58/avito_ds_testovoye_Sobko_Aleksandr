"""Аудит исходных Parquet. Не используется как источник признаков модели."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


def audit(data, scratch=Path("work")):
    scratch.mkdir(parents=True, exist_ok=True)
    stats = {}
    with (
        TemporaryDirectory(prefix="audit-", dir=scratch) as tmp,
        duckdb.connect(
            config={
                "threads": 4,
                "memory_limit": "7GB",
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db,
    ):

        def one(sql):
            cursor = db.execute(sql)
            return dict(zip([c[0] for c in cursor.description], cursor.fetchone()))

        for table in ("catalog", "requests", "history"):
            file = data / (table + ".parquet")
            relation = db.read_parquet(str(file))
            relation.create_view(table)
            nulls = ", ".join(f'count(*)-count("{c}") AS "{c}"' for c in relation.columns)
            stats[table] = {
                "bytes": file.stat().st_size,
                "columns": dict(zip(relation.columns, map(str, relation.types))),
                "nulls": one(f"SELECT {nulls} FROM {table}"),
                **one(f"SELECT count(*) AS rows FROM {table}"),
            }

        cat, req, hist = [stats[k] for k in ("catalog", "requests", "history")]
        cat.update(
            one("""
            SELECT count(DISTINCT item_id) AS items,
                   count(*)-count(DISTINCT item_id) AS duplicate_item_ids,
                   count(DISTINCT microcat_id) AS microcategories,
                   count(DISTINCT region_id) AS regions,
                   count(DISTINCT location_id) AS locations
            FROM catalog
        """)
        )
        req.update(
            one("""
            SELECT count(DISTINCT user_id) AS users, count(DISTINCT anchor_item_id) AS anchors,
                   count(*)-count(DISTINCT request_id) AS duplicate_request_ids,
                   count(*)-count(DISTINCT (user_id,anchor_item_id)) AS duplicate_user_anchor_pairs,
                   min(anchor_view_offset_us) AS min_us, max(anchor_view_offset_us) AS max_us,
                   count(c.item_id) AS rows_with_anchor_in_catalog,
                   count(*) FILTER (WHERE c.microcat_id IS NOT NULL AND c.region_id IS NOT NULL)
                       AS rows_with_known_group
            FROM requests LEFT JOIN catalog c ON anchor_item_id=c.item_id
        """)
        )
        db.execute("""
            CREATE TEMP TABLE groups_by_key AS
            SELECT microcat_id, region_id, count(*) AS n FROM catalog
            WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL GROUP BY ALL
        """)
        size = """SELECT count(*) AS observations, min(n) AS minimum,
                  quantile_disc(n, 0.05) AS p05, quantile_disc(n, 0.25) AS p25,
                  quantile_disc(n, 0.50) AS median, quantile_disc(n, 0.90) AS p90,
                  quantile_disc(n, 0.99) AS p99, max(n) AS maximum,
                  countif(n<=10) AS size_le_10, sum(n) AS sum_sizes FROM groups_by_key"""
        cat["sizes_by_group"] = one(size)
        req["sizes_per_request_including_anchor"] = one(
            size
            + """
            JOIN catalog USING (microcat_id, region_id) JOIN requests ON anchor_item_id=item_id
        """
        )

        hist.update(
            one("""
            SELECT min(event_time_offset_us) AS min_us, max(event_time_offset_us) AS max_us,
                   countif(event_time_offset_us % 1000000 <> 0) AS subsecond_rows,
                   count(DISTINCT user_id) AS users, count(DISTINCT item_id) AS items
            FROM history
        """)
        )
        hist["event_counts"] = dict(
            db.execute("""
            SELECT event_type, count(*) FROM history GROUP BY event_type ORDER BY event_type
        """).fetchall()
        )
        hist.update(
            one("""
            SELECT count(c.item_id) AS rows_with_item_in_catalog,
                   countif(c.microcat_id IS NOT NULL AND c.region_id IS NOT NULL)
                       AS rows_with_known_catalog_group,
                   countif(c.item_id IS NOT NULL AND (c.microcat_id IS DISTINCT FROM h.microcat_id
                        OR c.region_id IS DISTINCT FROM h.region_id)) AS group_mismatch_in_catalog,
                   countif(c.item_id IS NOT NULL AND c.location_id IS DISTINCT FROM h.location_id)
                       AS location_mismatch_in_catalog
            FROM history h LEFT JOIN catalog c USING (item_id)
        """)
        )
        db.execute("""
            CREATE TEMP TABLE msgs AS
            SELECT user_id, item_id, min(event_time_offset_us) AS first_msg, count(*) AS n
            FROM history WHERE event_type='first_text_message' GROUP BY user_id, item_id
        """)
        hist["message_pairs"] = one("""
            WITH pairs AS (
                SELECT m.user_id, m.item_id, m.n, m.first_msg, min(v.event_time_offset_us) AS first_view
                FROM msgs m LEFT JOIN history v
                  ON m.user_id=v.user_id AND m.item_id=v.item_id AND v.event_type='view'
                GROUP BY ALL
            )
            SELECT count(*) AS unique_pairs, countif(n>1) AS pairs_with_repeats,
                   coalesce(sum(n-1),0) AS extra_message_rows, count(first_view) AS also_viewed,
                   countif(first_view<first_msg) AS first_view_earlier,
                   countif(first_view=first_msg) AS first_view_at_message,
                   countif(first_view>first_msg) AS first_view_later
            FROM pairs
        """)
        # Сравниваем все поля, без приближённых счётчиков и риска коллизии хешей.
        hist.update(
            one("""
            SELECT countif(n>1) AS repeated_distinct_rows, coalesce(sum(n-1),0) AS extra_exact_duplicates
            FROM (SELECT *, count(*) AS n FROM history GROUP BY ALL)
        """)
        )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("work"))
    args = parser.parse_args()
    output = json.dumps(audit(args.data, args.scratch), indent=2, ensure_ascii=False)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output)
