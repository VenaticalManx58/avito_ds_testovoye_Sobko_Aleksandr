// поиск соседей по нескольким исходным объявлениям с ограниченным обходом.
// входные и выходные массивы принадлежат Python; плотная матрица объявлений не нужна.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <unordered_map>
#include <vector>
using namespace std;
using Long = int64_t;
struct Link {
    int pos, seed, gid;
};
struct Related {
    int common = 0;
    float mass = 0;
    int end = -1;
    float related = 0;
    float inverse = 0;
};
// признаки связей, переходов с поправкой на активность и близких сессий.
constexpr int NF = 60;
extern "C" int feature_count() { return NF; }
struct Item {
    int id, stamp = -1;
    uint64_t seeds = 0;
    int last_action = -1, last_gid = -1, last_hit = -1;
    float f[NF] = {};
    bool blocked = false, offer = false;
    explicit Item(int id_) : id(id_) { f[13] = f[14] = 9999; }
};
extern "C" int expand(int n, int threads, int maxout, Long cut, const int *it, const int *user,
                      const Long *ts, const uint8_t *event, const int *ptr, const int *idx,
                      const int *ug, const int *us, const int *support, const int *qu,
                      const int *anchor, const int *group_start, const int *group_end,
                      const int *seed_ptr, const int *seed_id, const float *seed_weight,
                      const int *hist_ptr, const int *hist_id, const int *blocked, const int *pop,
                      const int *hot, const int *local, const int *loc_left, const int *loc_right,
                      int *out_id, float *out_f, int *out_n, const int *n_groups,
                      const int *buyer_intent, const float *seed_age) {
    atomic<int> task(0), bad(0);
    vector<thread> pool;
    for (int w = 0; w < threads; w++)
        pool.emplace_back([&] {
            vector<int> table, hits, order, offers;
            vector<Link> links;
            vector<Item> cand;
            unordered_map<int, Related> shared;
            while (true) {
                int r = task.fetch_add(1);
                if (r >= n)
                    break;
                int a = anchor[r], lo = group_start[r], hi = group_end[r];
                if (int(table.size()) < hi - lo)
                    table.resize(hi - lo, -1);
                cand.clear();
                offers.clear();
                links.clear();
                shared.clear();
                auto get = [&](int i) -> Item & {
                    int &j = table[i - lo];
                    if (j < 0) {
                        j = cand.size();
                        cand.emplace_back(i);
                    }
                    return cand[j];
                };
                auto offer = [&](Item &x) {
                    if (!x.blocked && !x.offer) {
                        x.offer = true;
                        offers.push_back(table[x.id - lo]);
                    }
                };
                get(a).blocked = true;
                int nh = 0;
                for (int j = hist_ptr[r]; j < hist_ptr[r + 1]; j++) {
                    Item &x = get(hist_id[j]);
                    if (blocked[j])
                        x.blocked = true;
                    else if (!x.blocked && nh < 100) {
                        x.f[0] = ++nh;
                        offer(x);
                    }
                }
                // сначала идёт опора, затем недавние просмотры, избранное и сообщения.
                // для каждого другого покупателя берём один последний визит строго до отсечения.
                for (int l = seed_ptr[r]; l < seed_ptr[r + 1]; l++) {
                    int s = seed_id[l], limit = s == a ? 600 : 240;
                    hits.clear();
                    for (int j = ptr[s]; j < ptr[s + 1]; j++) {
                        int p = idx[j];
                        if (ts[p] >= cut || user[p] == qu[r])
                            continue;
                        if (hits.empty() || user[hits.back()] != user[p])
                            hits.push_back(p);
                        else
                            hits.back() = p;
                    }
                    if (int(hits.size()) > limit) {
                        partial_sort(
                            hits.begin(), hits.begin() + limit, hits.end(),
                            [&](int p, int q) { return ts[p] != ts[q] ? ts[p] > ts[q] : p < q; });
                        hits.resize(limit);
                    }
                    float strength = seed_weight[l] / sqrtf(support[s] + 6.f);
                    for (int p : hits) {
                        int gid = ug[p];
                        if (s < lo || s >= hi) {
                            // для той же микрокатегории в другом регионе ищем действия этого покупателя
                            // в целевой группе; учитываем только наблюдаемые пересечения.
                            if (s < lo) {
                                while (gid < *n_groups && user[us[gid]] == user[p] &&
                                       it[us[gid]] < lo)
                                    gid++;
                            } else {
                                while (gid >= 0 && user[us[gid]] == user[p] && it[us[gid]] >= hi)
                                    gid--;
                            }
                            if (gid < 0 || gid >= *n_groups || user[us[gid]] != user[p] ||
                                it[us[gid]] < lo || it[us[gid]] >= hi || ts[us[gid]] >= cut)
                                continue;
                        }
                        links.push_back({p, l, gid});
                        Related &rel = shared[gid];
                        if (rel.end < 0) {
                            rel.end = int(lower_bound(ts + us[gid], ts + us[gid + 1], cut) - ts);
                            rel.inverse = 1.f / sqrtf(5.f + float(rel.end - us[gid]));
                        }
                        rel.common++;
                        rel.mass += strength;
                    }
                }
                // сходство с покупателем определяется общими исходными объявлениями
                // с поправкой на его активность; повторные клики не добавляют новых пересечений.
                for (auto &kv : shared) {
                    Related &u = kv.second;
                    u.related = u.mass * u.inverse * sqrtf(float(u.common));
                }
                // перед суммированием собираем исходные объявления одного покупателя вместе.
                stable_sort(links.begin(), links.end(),
                            [](Link a, Link b) { return a.gid < b.gid; });
                int serial = 0;
                for (Link z : links) {
                    int p = z.pos, l = z.seed, s = it[p], g = z.gid;
                    int own = buyer_intent[l];
                    Related rel = shared[g];
                    float sw = seed_weight[l] / sqrtf(support[s] + 6.f);
                    // предыдущий визит может показать исходную сессию поиска.
                    int last = p;
                    int first = max(us[ug[p]], p - 64);
                    ++serial;
                    int visits = 0;
                    for (int p0 = last; p0 >= first; p0--) {
                        if (it[p0] != s)
                            continue;
                        if (p0 != last && ts[p] - ts[p0] < 1800LL * 1000000)
                            continue;
                        if (++visits > 2)
                            break;
                        p = p0;
                        float age = (cut - ts[p]) / 3.6e9;
                        float decay = exp2f(-age / 240.f);
                        bool cross = g != ug[p];
                        int center =
                            cross ? int(lower_bound(ts + us[g], ts + us[g + 1], ts[p]) - ts) : p;
                        const int b = max(us[g], center - 24),
                                  e = min(rel.end, center + 25 - int(cross));
                        float scale = 1.f / sqrtf(float(center - b + 1));
                        // сначала обходим ближайшие события; связь учитываем один раз на покупателя, исходное объявление и кандидата.
                        // избранное и сообщения дают отдельные сигналы сильного действия.
                        for (int k = 1; k <= 48; k++) {
                            int d = (k + 1) / 2;
                            int j = center + (k % 2 ? d - int(cross) : -d);
                            if (j < b || j >= e || ts[j] >= cut)
                                continue;
                            int i = it[j];
                            if (i == s || i == a)
                                continue;
                            float gap = (ts[j] - ts[p]) / 3.6e9;
                            if (fabsf(gap) > 72)
                                continue;
                            Item &x = get(i);
                            if (x.blocked)
                                continue;
                            float *v = x.f;
                            float weight =
                                sw * decay / (sqrtf(float(d)) * (1.f + fabsf(gap) * .25f));
                            if (x.stamp != serial) {
                                // признаки двухшаговых переходов без немедленного возврата,
                                // сходства сессий, давности и общего интереса.
                                float shortness = 1.f / (1.f + fabsf(gap) * 18.f);
                                float proximity = 1.f / sqrtf(float(d));
                                float fresh = 1.f / (1.f + float(cut - ts[j]) / 8.64e10f);
                                float affinity = rel.related * proximity * (.25f + shortness);
                                float strong = sw * proximity * shortness * rel.inverse;
                                if (x.last_gid != g) {
                                    v[51] += 1;
                                    v[52] += rel.related;
                                    v[53] += rel.inverse * rel.inverse;
                                    x.last_gid = g;
                                }
                                v[54] += float(fabsf(gap) < 1.f / 60.f && age < 24);
                                v[55] += float(age < 1) * weight;
                                v[56] += float(event[p] == 0 && gap < 0 && gap > -.1f) * affinity;
                                v[57] += float((s == a || own > 0) && fabsf(gap) < .01f);
                                v[28] += affinity;
                                v[29] = max(v[29], affinity);
                                v[30] += strong;
                                v[31] += weight * rel.inverse * rel.inverse;
                                v[32] += affinity * fresh;
                                v[33] += float(rel.common >= 3);
                                v[34] += strong * float(gap > 0);
                                v[35] += float(own == 2) * weight;
                                v[36] += float(own == 1) * weight;
                                v[37] += float(own > 0) * affinity;
                                v[38] += float(seed_age[l] <= 6) * strong;
                                v[39] += float(d > 16 || visits > 1) * weight;
                                v[40] = max(v[40], fresh * affinity);
                                v[41] += weight / (.1f + fabsf(seed_age[l] - age));
                                v[42] += float(fabsf(gap) < 1.f / 60.f) * rel.inverse;
                                v[43] += affinity * float(s == a);
                                v[44] += rel.inverse * rel.inverse / (support[s] + 2.f);

                                x.stamp = serial;
                                x.seeds |= 1ULL << (l - seed_ptr[r]);
                                if (cross) {
                                    v[25] += 1;
                                    v[26] += weight;
                                }
                                if (gap > 0 && gap < .1f)
                                    v[27] += weight;
                                v[1] += 1;
                                v[2] += weight;
                                v[3] = max(v[3], weight);
                                v[4] += weight * (rel.mass + .05f) * min(10, rel.common);
                                v[5] = max(v[5], float(rel.common));
                                v[6] += weight * scale;
                                v[7] += float(fabsf(gap) < .01f);
                                v[8] += float(d == 1);
                                v[9] += float(gap > 0) * weight;
                                v[13] = min(v[13], fabsf(gap) * 3600);
                                v[14] = min(v[14], age);
                                if (s == a) {
                                    v[15] += 1;
                                    v[16] += weight;
                                    v[17] += float(d == 1);
                                }
                                if (event[p] == 2)
                                    v[18] += weight;
                                if (event[p] == 1)
                                    v[19] += weight;
                            }
                            if (event[j] == 2 && x.last_hit != g) {
                                v[58] += 1;
                                v[59] += rel.related;
                                x.last_hit = g;
                            }
                            if (event[j] > 0 && x.last_action != serial) {
                                v[45] += weight * float(event[j] == 2 && own == 2);
                                v[46] += weight * float(event[j] == 2 && event[p] == 2);
                                v[47] += weight * float(event[j] == 1 && event[p] == 1);
                                v[48] += rel.related / sqrtf(float(d)) * float(event[j] == 2);
                                x.last_action = serial;
                            }
                            if (event[j] == 1)
                                v[10] += weight;
                            if (event[j] == 2) {
                                v[11] += weight;
                                if (gap > 0 && event[p] == 0)
                                    v[12] += weight;
                                if (s == a && gap > 0 && event[p] == 0)
                                    v[20] += 1;
                            }
                        }
                    }
                }
                order.clear();
                for (int j = 0; j < int(cand.size()); j++) {
                    Item &x = cand[j];
                    if (!x.seeds)
                        continue;
                    float *v = x.f;
                    v[21] = __builtin_popcountll(x.seeds);
                    v[22] = (v[2] + 2 * v[4] + .6f * v[10] + 2 * v[11] + v[12] + .25f * v[16]) *
                            (1.f + .25f * logf(v[21])) / powf(support[x.id] + 5.f, .30f);
                    v[49] = (v[28] + v[32] + 8 * v[30] + 2 * v[37] + 3 * v[48] + 2 * v[35] +
                             2 * v[46]) /
                            powf(support[x.id] + 3.f, .47f);
                    order.push_back(j);
                }
                int ne = min(180, int(order.size()));
                partial_sort(order.begin(), order.begin() + ne, order.end(), [&](int i, int j) {
                    float x = cand[i].f[22], y = cand[j].f[22];
                    return x != y ? x > y : cand[i].id < cand[j].id;
                });
                for (int k = 0; k < ne; k++) {
                    Item &x = cand[order[k]];
                    x.f[23] = k + 1;
                    offer(x);
                }
                // добавляем кандидатов по сходству сессий и связям с поправкой на популярность.
                int ns = min(185, int(order.size()));
                partial_sort(order.begin(), order.begin() + ns, order.end(), [&](int i, int j) {
                    float x = cand[i].f[49], y = cand[j].f[49];
                    return x != y ? x > y : cand[i].id < cand[j].id;
                });
                for (int k = 0; k < ns; k++) {
                    Item &x = cand[order[k]];
                    x.f[50] = k + 1;
                    offer(x);
                }
                for (int j = 0; j < 3; j++) {
                    int rank = 0;
                    for (int k = loc_left[3 * r + j];
                         k < loc_right[3 * r + j] && rank < (j ? 18 : 40); k++) {
                        Item &x = get(local[k]);
                        if (x.blocked)
                            continue;
                        x.f[24] = ++rank + (j ? 40 * j : 0);
                        offer(x);
                    }
                }
                // объединяем тренд и популярность; при нехватке продолжаем список популярности.
                for (int j = lo, k = 0; j < hi && k < 55; j++) {
                    Item &x = get(hot[j]);
                    if (!x.blocked) {
                        k++;
                        offer(x);
                    }
                }
                for (int j = lo, k = 0; j < hi && (k < 45 || offers.size() < 100); j++) {
                    Item &x = get(pop[j]);
                    if (!x.blocked) {
                        k++;
                        offer(x);
                    }
                }
                if (int(offers.size()) > maxout) {
                    bad = 1;
                    break;
                }
                out_n[r] = offers.size();
                int slot = r * maxout;
                for (int j : offers) {
                    out_id[slot] = cand[j].id;
                    copy_n(cand[j].f, NF, out_f + Long(slot) * NF);
                    slot++;
                }
                for (auto &x : cand)
                    table[x.id - lo] = -1;
            }
        });
    for (auto &t : pool)
        t.join();
    return bad;
}
