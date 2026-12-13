"""Проверка гипотезы о выборе опорных просмотров. Никаких меток из будущего."""

import argparse
import json
from pathlib import Path

import duckdb


def inspect(data: Path) -> dict:
    db = duckdb.connect(config={"threads": 4, "memory_limit": "5GB"})

    def row(query):
        result = db.execute(query)
        return dict(zip([x[0] for x in result.description], result.fetchone()))

    names = ["requests"]
    if (data / "requests_extra.parquet").is_file():
        names.append("requests_extra")
    for name in ["catalog", "history"] + names:
        db.read_parquet(str(data / f"{name}.parquet")).create_view(name)

    report = {
        "history": row("""
        SELECT min(event_time_offset_us) min_us, max(event_time_offset_us) max_us,
               count(*) AS events, countif(event_time_offset_us >= 0) at_or_after_zero
        FROM history
    """)
    }
    # В файле наблюдения заканчиваются за секунду до 0. Строим окно [-6 ч, 0).
    db.execute("""
        CREATE TEMP TABLE recent AS
        SELECT user_id, item_id, event_type, event_time_offset_us AS t
        FROM history WHERE event_time_offset_us >= -21600000000 AND event_time_offset_us < 0;
        CREATE TEMP TABLE activity AS
        SELECT user_id, max(t) last_event, max(t) FILTER (event_type='view') last_view
        FROM recent GROUP BY user_id;
        CREATE TEMP TABLE views_by_pair AS
        SELECT user_id, item_id, min(t) AS first_t, max(t) AS last_t, count(*) AS n
        FROM recent WHERE event_type='view' GROUP BY user_id, item_id;
        CREATE TEMP TABLE seen AS
        SELECT v.*, c.item_id IS NOT NULL AS in_catalog, c.microcat_id, c.region_id
        FROM views_by_pair v LEFT JOIN catalog c USING(item_id);
        CREATE TEMP TABLE anchors AS
        WITH ranked AS (
            SELECT *, max(last_t) OVER (PARTITION BY user_id, microcat_id, region_id) AS top_t
            FROM seen WHERE in_catalog AND region_id IS NOT NULL AND microcat_id IS NOT NULL
        )
        SELECT user_id, microcat_id, region_id, top_t, min(item_id) AS min_id,
               max(item_id) AS max_id, count(*) AS n_top
        FROM ranked WHERE last_t=top_t GROUP BY ALL;
    """)
    report["last_6h"] = row("""
        SELECT sum(n) AS views, count(*) AS pairs, countif(in_catalog) AS in_catalog,
               countif(in_catalog AND region_id IS NULL) AS pairs_null_region,
               count(DISTINCT (user_id, microcat_id, region_id))
                   FILTER (WHERE in_catalog AND region_id IS NULL) AS groups_null_region,
               (SELECT count(*) FROM anchors) AS groups_eligible,
               (SELECT countif(n_top>1) FROM anchors) AS tied_groups
        FROM seen
    """)
    # Дополнительная проверка направления времени, без использования в ранжировании.
    report["last_6h_time_order"] = row("""
        WITH messages AS (
            SELECT user_id, item_id, min(t) AS message_t
            FROM recent WHERE event_type='first_text_message' GROUP BY user_id, item_id
        )
        SELECT count(*) AS pairs_with_message, countif(first_t IS NULL) AS no_view,
               countif(first_t < message_t) AS first_view_smaller_offset,
               countif(first_t = message_t) AS same_offset,
               countif(first_t > message_t) AS first_view_larger_offset
        FROM messages LEFT JOIN views_by_pair USING(user_id, item_id)
    """)
    for name in names:
        report[name] = row(f"""
            SELECT count(*) AS n, count(DISTINCT request_id) AS request_ids,
                count(DISTINCT user_id) AS users, count(DISTINCT item_id) AS items,
                count(DISTINCT (user_id, item_id)) AS pairs,
                count(DISTINCT (user_id, microcat_id, region_id)) AS user_groups,
                min(anchor_view_offset_us) AS min_us, max(anchor_view_offset_us) AS max_us,
                countif(in_catalog) AS seen_in_catalog,
                countif(n>1) AS multiple_views,
                countif(anchor_view_offset_us=last_t) AS latest_for_pair,
                countif(anchor_view_offset_us=last_t AND last_t=top_t) AS latest_for_group,
                countif(n_top>1) AS groups_with_ties,
                countif(anchor_view_offset_us=top_t AND item_id=min_id) AS match_min_tie,
                countif(anchor_view_offset_us=top_t AND item_id=max_id) AS match_max_tie,
                countif(last_event>anchor_view_offset_us) AS later_user_event,
                countif(last_view>anchor_view_offset_us) AS later_user_view
            FROM (SELECT *, anchor_item_id AS item_id FROM {name}) q
            LEFT JOIN seen USING(user_id, item_id)
            LEFT JOIN anchors USING(user_id, microcat_id, region_id)
            LEFT JOIN activity USING(user_id)
        """)
    if "requests_extra" in names:
        report["comparison"] = row("""
            SELECT (SELECT count(*) FROM (FROM requests EXCEPT ALL FROM requests_extra))
                       AS missing_from_extra,
                   (SELECT count(*) FROM requests_extra SEMI JOIN requests USING(user_id))
                       AS extra_for_main_users
        """)
    db.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    text = json.dumps(inspect(args.data), indent=2, ensure_ascii=False)
    print(text)
    if args.report:
        args.report.parent.mkdir(exist_ok=True, parents=True)
        args.report.write_text(text + "\n", encoding="utf-8")
