"""OULAD / BBB: прогноз риска неуспешного завершения курса к концу дня 27.

Воспроизводимый расчёт: выборка, признаки, описательные статистики,
критерий Манна—Уитни, логистическая регрессия и MLP, рекомендации.
Все результаты складываются в out/results.json и out/*.png.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG = 42
DATA = "data"
OUT = "out"
CUTOFF = 27          # конец дня 27
MODULE = "BBB"
TRAIN_PRES = "2013J"
TEST_PRES = "2014J"
WEEKS = [(0, 6), (7, 13), (14, 20), (21, 27)]

os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False})


def load():
    kw = dict(na_values="?")
    si = pd.read_csv(f"{DATA}/studentInfo.csv", **kw)
    reg = pd.read_csv(f"{DATA}/studentRegistration.csv", **kw)
    vle = pd.read_csv(f"{DATA}/vle.csv", **kw)
    sv = pd.read_csv(f"{DATA}/studentVle.csv", usecols=["id_site", "id_student", "date", "sum_click"], **kw)
    asm = pd.read_csv(f"{DATA}/assessments.csv", **kw)
    sa = pd.read_csv(f"{DATA}/studentAssessment.csv", **kw)
    return si, reg, vle, sv, asm, sa


def build_cohort(si, reg):
    """Студенты BBB выбранных потоков, зарегистрированные к дню 27 и не ушедшие."""
    info = si[(si.code_module == MODULE) & (si.code_presentation.isin([TRAIN_PRES, TEST_PRES]))].copy()
    info = info.merge(reg[["code_module", "code_presentation", "id_student",
                           "date_registration", "date_unregistration"]],
                      on=["code_module", "code_presentation", "id_student"], how="left")
    info["y"] = info.final_result.isin(["Fail", "Withdrawn"]).astype(int)
    keep = (info.date_registration <= CUTOFF) & (info.date_unregistration.isna() | (info.date_unregistration > CUTOFF))
    dropped = info[~keep].copy()
    cohort = info[keep].copy()
    return cohort, dropped, info


def build_features(cohort, vle, sv, asm, sa):
    """Признаки только из событий с date <= 27."""
    bbb_sites = set(vle[vle.code_module == MODULE].id_site)
    act = vle[vle.code_module == MODULE][["id_site", "activity_type", "code_presentation"]]
    ev = sv[sv.id_site.isin(bbb_sites) & (sv.date >= 0) & (sv.date <= CUTOFF)].copy()
    ev = ev.merge(act, on="id_site", how="left")

    keys = cohort[["code_presentation", "id_student"]]
    ev = ev.merge(keys, on=["code_presentation", "id_student"], how="inner")

    g = ev.groupby(["code_presentation", "id_student"])
    f = pd.DataFrame({
        "total_clicks": g.sum_click.sum(),
        "active_days": g.date.nunique(),
        "distinct_sites": g.id_site.nunique(),
        "mean_clicks_active_day": g.sum_click.sum() / g.date.nunique(),
        "last_active_day": g.date.max(),
    })
    for i, (a, b) in enumerate(WEEKS, start=1):
        sub = ev[(ev.date >= a) & (ev.date <= b)]
        gg = sub.groupby(["code_presentation", "id_student"])
        f[f"clicks_w{i}"] = gg.sum_click.sum()
        f[f"active_days_w{i}"] = gg.date.nunique()

    def by_type(types, name):
        sub = ev[ev.activity_type.isin(types)]
        f[name] = sub.groupby(["code_presentation", "id_student"]).sum_click.sum()

    by_type(["forumng"], "forum_clicks")
    by_type(["oucontent", "resource", "subpage", "sharedsubpage", "url", "homepage", "glossary"], "content_clicks")
    by_type(["quiz", "questionnaire"], "quiz_clicks")

    feats = cohort[["code_presentation", "id_student", "y", "final_result"]].merge(
        f, left_on=["code_presentation", "id_student"], right_index=True, how="left")
    fill_cols = [c for c in feats.columns if c not in ("code_presentation", "id_student", "y", "final_result", "last_active_day")]
    feats[fill_cols] = feats[fill_cols].fillna(0)
    feats["last_active_day"] = feats.last_active_day.fillna(-1)
    feats["days_since_last_activity"] = np.where(feats.last_active_day < 0, CUTOFF + 1,
                                                 CUTOFF - feats.last_active_day)
    feats["active_weeks"] = (feats[[f"active_days_w{i}" for i in range(1, 5)]] > 0).sum(axis=1)

    # задания
    rel = asm[(asm.code_module == MODULE) & (asm.code_presentation.isin([TRAIN_PRES, TEST_PRES]))]
    rel = rel[rel.date.notna()].copy()
    rel["date"] = rel.date.astype(int)
    due = rel[rel.date <= CUTOFF][["code_presentation", "id_assessment", "date", "assessment_type"]]
    sub = sa[sa.id_assessment.isin(rel.id_assessment)][["id_assessment", "id_student", "date_submitted", "is_banked"]]
    sub = sub.merge(rel[["code_presentation", "id_assessment", "date"]], on="id_assessment", how="left")
    sub = sub.merge(cohort[["code_presentation", "id_student"]], on=["code_presentation", "id_student"], how="inner")
    sub["on_time"] = (sub.date_submitted <= CUTOFF) & (sub.date_submitted <= sub.date)
    sub["any_by_cutoff"] = sub.date_submitted <= CUTOFF
    sub["banked"] = sub.is_banked.fillna(0).astype(int) == 1

    # по каждому студенту и заданию со сроком до дня 27
    stu_sub = sub.groupby(["code_presentation", "id_student", "id_assessment"]).agg(
        any_by_cutoff=("any_by_cutoff", "max"), banked=("banked", "max"),
        on_time=("on_time", "max")).reset_index()
    cross = cohort[["code_presentation", "id_student"]].merge(due, on="code_presentation", how="left")
    cross = cross.merge(stu_sub, on=["code_presentation", "id_student", "id_assessment"], how="left")
    for c in ("any_by_cutoff", "banked", "on_time"):
        cross[c] = cross[c].fillna(False).astype(bool)
    cross["overdue"] = (~cross.any_by_cutoff) & (~cross.banked)
    ag = cross.groupby(["code_presentation", "id_student"]).agg(
        n_due=("id_assessment", "nunique"), overdue=("overdue", "sum"),
        on_time=("on_time", "sum"), banked=("banked", "sum"))
    feats = feats.merge(ag, left_on=["code_presentation", "id_student"], right_index=True, how="left")
    feats[["n_due", "overdue", "on_time", "banked"]] = feats[["n_due", "overdue", "on_time", "banked"]].fillna(0)
    feats["submitted_ratio"] = np.where(feats.n_due > 0, feats.on_time / feats.n_due, np.nan)

    feats = feats.drop(columns=["last_active_day"])
    for c in LOG_COLS:
        feats["log_" + c] = np.log1p(feats[c])
    return feats, ev, cross


LOG_COLS = ["total_clicks", "mean_clicks_active_day", "clicks_w1", "clicks_w2",
            "clicks_w3", "clicks_w4", "forum_clicks", "content_clicks", "quiz_clicks"]
FEATURES = ["active_days", "log_total_clicks", "distinct_sites",
            "log_clicks_w1", "log_clicks_w2", "log_clicks_w3", "log_clicks_w4",
            "overdue", "days_since_last_activity", "log_forum_clicks", "log_content_clicks"]


def cliffs_delta(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    gt = sum((xi > y).sum() for xi in x)
    lt = sum((xi < y).sum() for xi in x)
    return (gt - lt) / (len(x) * len(y))


def evaluate(name, y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "model": name, "threshold": float(thr),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y)), "positives": int(y.sum()),
    }


def bootstrap_ap(y, score, n_boot=2000, seed=RNG):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    score = np.asarray(score)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], score[idx]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def tune_threshold(y, score):
    grid = np.unique(np.round(np.quantile(score, np.linspace(0.01, 0.99, 197)), 6))
    best_f1, best_t = -1, .5
    for t in grid:
        v = f1_score(y, (score >= t).astype(int), zero_division=0)
        if v > best_f1:
            best_f1, best_t = v, float(t)
    best_rec, best_tr = -1, .5
    for t in grid:
        p = (score >= t).astype(int)
        r = recall_score(y, p, zero_division=0)
        pr = precision_score(y, p, zero_division=0)
        if r >= .80 and pr > best_rec:
            best_rec, best_tr = pr, float(t)
    return best_t, best_f1, best_tr


def main():
    si, reg, vle, sv, asm, sa = load()
    cohort, dropped, info = build_cohort(si, reg)
    feats, ev, cross = build_features(cohort, vle, sv, asm, sa)

    res = {}
    res["dataset"] = {
        "module": MODULE, "train": TRAIN_PRES, "test": TEST_PRES, "cutoff_day": CUTOFF,
        "total_students_module": {p: int((info.code_presentation == p).sum()) for p in [TRAIN_PRES, TEST_PRES]},
        "dropped": {p: int((dropped.code_presentation == p).sum()) for p in [TRAIN_PRES, TEST_PRES]},
        "dropped_reasons": {
            p: {
                "unregistered_by_cutoff": int(((dropped.code_presentation == p) & (dropped.date_unregistration <= CUTOFF)).sum()),
                "registered_after_cutoff": int(((dropped.code_presentation == p) & (dropped.date_registration > CUTOFF)).sum()),
            } for p in [TRAIN_PRES, TEST_PRES]},
        "cohort": {p: int((cohort.code_presentation == p).sum()) for p in [TRAIN_PRES, TEST_PRES]},
        "final_result_cohort": {p: {k: int(v) for k, v in cohort[cohort.code_presentation == p].final_result.value_counts().items()} for p in [TRAIN_PRES, TEST_PRES]},
        "final_result_all": {p: {k: int(v) for k, v in info[info.code_presentation == p].final_result.value_counts().items()} for p in [TRAIN_PRES, TEST_PRES]},
        "positive_share": {p: float(cohort[cohort.code_presentation == p].y.mean()) for p in [TRAIN_PRES, TEST_PRES]},
        "overlap_students": int(len(set(cohort[cohort.code_presentation == TRAIN_PRES].id_student) & set(cohort[cohort.code_presentation == TEST_PRES].id_student))),
    }
    # пересечение студентов выкидываем из обучающего потока
    overlap = set(cohort[cohort.code_presentation == TRAIN_PRES].id_student) & set(cohort[cohort.code_presentation == TEST_PRES].id_student)
    res["dataset"]["overlap_removed_from_train"] = len(overlap)

    tr = feats[(feats.code_presentation == TRAIN_PRES) & (~feats.id_student.isin(overlap))].copy()
    te = feats[feats.code_presentation == TEST_PRES].copy()

    # описательные статистики
    desc = {}
    for p in [TRAIN_PRES, TEST_PRES]:
        c = cohort[cohort.code_presentation == p]
        f = feats[feats.code_presentation == p]
        zero = int((f.total_clicks == 0).sum())
        desc[p] = {
            "n": int(len(c)),
            "zero_activity": zero,
            "zero_activity_share": zero / len(c),
            "active_days": {"mean": float(f.active_days.mean()), "median": float(f.active_days.median()),
                            "q1": float(f.active_days.quantile(.25)), "q3": float(f.active_days.quantile(.75)),
                            "iqr": float(f.active_days.quantile(.75) - f.active_days.quantile(.25)),
                            "min": float(f.active_days.min()), "max": float(f.active_days.max())},
            "total_clicks": {"mean": float(f.total_clicks.mean()), "median": float(f.total_clicks.median()),
                             "q1": float(f.total_clicks.quantile(.25)), "q3": float(f.total_clicks.quantile(.75)),
                             "iqr": float(f.total_clicks.quantile(.75) - f.total_clicks.quantile(.25)),
                             "max": float(f.total_clicks.max())},
            "by_result": {k: {"n": int(len(g)), "active_days_median": float(g.active_days.median()),
                              "clicks_median": float(g.total_clicks.median()),
                              "zero_activity": int((g.total_clicks == 0).sum())}
                          for k, g in f.groupby("final_result")},
            "overdue": {int(k): int(v) for k, v in f.overdue.value_counts().items()},
            "n_due_max": int(f.n_due.max()),
        }
    res["descriptive"] = desc

    weekly = ev.groupby(["code_presentation", ev.date // 7 * 7]).sum_click.sum().reset_index()
    weekly.columns = ["presentation", "week_start", "clicks"]
    res["weekly_clicks"] = {p: [[int(w), int(c)] for w, c in zip(g.week_start, g.clicks)]
                            for p, g in weekly.groupby("presentation")}

    # график 1: клики по неделям, два потока
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for p in [TRAIN_PRES, TEST_PRES]:
        g = weekly[weekly.presentation == p]
        ax.plot(g.week_start / 7 + 1, g.clicks / 1000, marker="o", label=p)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("неделя курса")
    ax.set_ylabel("обращений, тыс.")
    ax.set_title("Активность по неделям, модуль BBB")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/weekly_activity.png")
    plt.close(fig)

    # график 2: активные дни по итогам обучения
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    order = ["Distinction", "Pass", "Fail", "Withdrawn"]
    data = [feats[(feats.code_presentation == TRAIN_PRES) & (feats.final_result == k)].active_days for k in order]
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, widths=.55)
    for patch, col in zip(bp["boxes"], ["#4c72b0", "#7aa6d6", "#d98b6a", "#c44e52"]):
        patch.set_facecolor(col)
        patch.set_alpha(.75)
    ax.set_ylabel("активных дней из 28")
    ax.set_title(f"Активные дни за первые 4 недели по итогу курса, {TRAIN_PRES}")
    fig.tight_layout()
    fig.savefig(f"{OUT}/active_days_by_result.png")
    plt.close(fig)

    # гипотеза: Манн—Уитни
    tr_feats = feats[feats.code_presentation == TRAIN_PRES]
    a = tr_feats[tr_feats.y == 0].active_days
    b = tr_feats[tr_feats.y == 1].active_days
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    delta = cliffs_delta(a.values, b.values)
    res["mwu"] = {
        "n_success": int(len(a)), "n_risk": int(len(b)),
        "median_success": float(a.median()), "q1_success": float(a.quantile(.25)), "q3_success": float(a.quantile(.75)),
        "median_risk": float(b.median()), "q1_risk": float(b.quantile(.25)), "q3_risk": float(b.quantile(.75)),
        "U": float(u), "p_value": float(p), "cliffs_delta": float(delta),
    }

    # модели
    Xtr_full, ytr_full = tr[FEATURES].values, tr.y.values
    Xte, yte = te[FEATURES].values, te.y.values
    Xtr, Xval, ytr, yval = train_test_split(Xtr_full, ytr_full, test_size=.3, stratify=ytr_full, random_state=RNG)
    res["split"] = {"train": int(len(ytr)), "val": int(len(yval)), "test": int(len(yte)),
                    "pos_train": float(ytr.mean()), "pos_val": float(yval.mean()), "pos_test": float(yte.mean())}

    models = {
        "logreg": Pipeline([("sc", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=RNG))]),
        "mlp": Pipeline([("sc", StandardScaler()),
                         ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-3,
                                               learning_rate_init=1e-3, max_iter=800, early_stopping=True,
                                               n_iter_no_change=30, validation_fraction=.15, random_state=RNG))]),
    }
    out = {}
    test_scores = {}
    for name, mdl in models.items():
        mdl.fit(Xtr, ytr)
        pv = mdl.predict_proba(Xval)[:, 1]
        t_f1, best_f1, t_rec = tune_threshold(yval, pv)
        pt = mdl.predict_proba(Xte)[:, 1]
        test_scores[name] = pt
        row = {"val_ap": float(average_precision_score(yval, pv)),
               "val_f1_at_best": float(best_f1),
               "threshold_f1": t_f1, "threshold_recall80": t_rec,
               "test": evaluate(name, yte, pt, t_f1),
               "test_recall_mode": evaluate(name, yte, pt, t_rec),
               "ap_ci95": bootstrap_ap(yte, pt)}
        if name == "mlp":
            row["n_iter"] = int(mdl.named_steps["clf"].n_iter_)
            row["layers"] = str(mdl.named_steps["clf"].hidden_layer_sizes)
        out[name] = row
    for name, pt in test_scores.items():
        t20 = float(np.quantile(pt, .8))
        out[name]["capacity_top20"] = evaluate(name + " top20", yte, pt, t20)
        out[name]["capacity_top20"]["warned"] = int((pt >= t20).sum())
    res["models"] = out

    # коэффициенты логистической регрессии (на стандартизованных признаках)
    coefs = models["logreg"].named_steps["clf"].coef_[0]
    res["logreg_coefs"] = {f: float(c) for f, c in sorted(zip(FEATURES, coefs), key=lambda x: -abs(x[1]))}

    # примеры рекомендаций из тестового потока
    te = te.reset_index(drop=True)
    scores = models["logreg"].predict_proba(te[FEATURES].values)[:, 1]
    mlp_scores = models["mlp"].predict_proba(te[FEATURES].values)[:, 1]
    te["score_lr"] = scores
    te["score_mlp"] = mlp_scores
    thr = out["logreg"]["threshold_f1"]

    def pick(mask, n=1):
        cand = te[mask].sort_values("score_lr", ascending=False)
        return cand.head(n)

    high_overdue = pick((te.score_lr >= thr) & (te.overdue > 0))
    high_noact = pick((te.score_lr >= thr) & (te.overdue == 0) & (te.days_since_last_activity >= 7) & (te.total_clicks > 0))
    low_done = te[(te.score_lr < thr) & (te.overdue == 0) & (te.n_due > 0) & (te.on_time == te.n_due)].sort_values("score_lr", ascending=True).head(1)
    examples = []
    for kind, row in [("overdue", high_overdue), ("inactive", high_noact), ("low_risk", low_done)]:
        if len(row) == 0:
            continue
        r = row.iloc[0]
        examples.append({
            "case": kind, "id_student": int(r.id_student),
            "risk_lr": float(r.score_lr), "risk_mlp": float(r.score_mlp),
            "threshold": float(thr), "final_result": r.final_result,
            "features": {k: (float(r[k]) if isinstance(r[k], (int, float, np.floating)) else r[k]) for k in
                         ["active_days", "total_clicks", "distinct_sites", "clicks_w1", "clicks_w2", "clicks_w3", "clicks_w4",
                          "days_since_last_activity", "n_due", "overdue", "on_time", "forum_clicks"]},
        })
    res["examples"] = examples

    # ---- правила рекомендаций ----
    upcoming = {}
    for p in [TRAIN_PRES, TEST_PRES]:
        up = asm[(asm.code_module == MODULE) & (asm.code_presentation == p)]
        up = up[up.date.notna()].copy()
        up["date"] = up.date.astype(int)
        up = up[up.date > CUTOFF].sort_values("date")
        if len(up):
            r0 = up.iloc[0]
            upcoming[p] = {"id_assessment": int(r0.id_assessment), "type": r0.assessment_type,
                           "date": int(r0.date), "weight": float(r0.weight)}
    res["upcoming_assessment"] = upcoming

    overdue_map = cross[cross.overdue].groupby(["code_presentation", "id_student"]).agg(
        id_assessment=("id_assessment", "first"), date=("date", "first")).reset_index()
    ov = {(r.code_presentation, r.id_student): (int(r.id_assessment), int(r.date))
          for r in overdue_map.itertuples()}

    def recommend(row, thr):
        key = (TEST_PRES, row.id_student)
        if row.score_lr >= thr and row.overdue > 0 and key in ov:
            aid, adate = ov[key]
            return "overdue", (f"Задание {aid} (срок — день {adate} курса) к концу 27-го дня не сдано. "
                               f"Уточните у преподавателя, можно ли его ещё сдать, и обсудите план по оставшимся работам.")
        if row.score_lr >= thr and row.overdue == 0 and row.days_since_last_activity >= 7:
            return "inactive", ("За последние семь дней нет обращений к платформе, просроченных заданий нет. "
                                "Вернитесь к материалам текущей недели; преподавателю стоит уточнить, "
                                "нет ли у студента трудностей с доступом или с обучением.")
        if row.score_lr < thr and row.overdue == 0:
            up = upcoming.get(TEST_PRES)
            tail = (f" Ближайшее задание — {up['id_assessment']} ({up['type']}), срок — день {up['date']} курса."
                    if up else "")
            return "low_risk", "Все задания со сроком до 27-го дня сданы, риск ниже порога." + tail
        if row.score_lr >= thr:
            return "watch", ("Риск выше порога, но просроченных заданий нет и активность за последнюю неделю есть. "
                             "Проверьте вместе со студентом, как идёт подготовка к ближайшему заданию.")
        return "low_risk_overdue", ("Риск ниже порога, но есть несданное задание со сроком до 27-го дня. "
                                    "Напомните о сроке и уточните, нужна ли помощь.")

    recs = te.apply(lambda r: recommend(r, thr), axis=1)
    te["rule"] = [r[0] for r in recs]
    te["recommendation"] = [r[1] for r in recs]
    res["rule_counts"] = {k: int(v) for k, v in te.rule.value_counts().items()}
    for e in res["examples"]:
        row = te[te.id_student == e["id_student"]].iloc[0]
        e["rule"] = row.rule
        e["recommendation"] = row.recommendation
        e["risk_band"] = "высокий" if row.score_lr >= thr else "ниже порога"

    # PR-кривая на тесте
    from sklearn.metrics import precision_recall_curve
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for name, sc_ in [("логистическая регрессия", scores), ("MLP", mlp_scores)]:
        pr, rc, _ = precision_recall_curve(yte, sc_)
        ax.plot(rc, pr, label=f"{name} (AP={out['logreg' if name.startswith('лог') else 'mlp']['test']['average_precision']:.3f})")
    ax.axhline(yte.mean(), ls="--", c="grey", lw=1, label=f"доля риска в тесте = {yte.mean():.2f}")
    ax.set_xlabel("полнота")
    ax.set_ylabel("точность положительных прогнозов")
    ax.set_title("PR-кривая на потоке 2014J")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/pr_curve.png")
    plt.close(fig)
    res["thresholds"] = {"logreg": out["logreg"]["threshold_f1"], "mlp": out["mlp"]["threshold_f1"]}
    # дополнительный эксперимент: поведение + академическая история и демография
    extra = cohort[["code_presentation", "id_student", "highest_education", "imd_band",
                    "age_band", "gender", "disability", "num_of_prev_attempts", "studied_credits"]]
    fx = feats.merge(extra, on=["code_presentation", "id_student"], how="left")
    cats = ["highest_education", "imd_band", "age_band", "gender", "disability"]
    fx[cats] = fx[cats].fillna("NA")
    cols = FEATURES + ["num_of_prev_attempts", "studied_credits"] + cats
    Xd = pd.get_dummies(fx[cols], columns=cats, drop_first=True)
    m_tr = (fx.code_presentation == TRAIN_PRES) & (~fx.id_student.isin(overlap))
    m_te = fx.code_presentation == TEST_PRES
    ext = Pipeline([("sc", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=4000, class_weight="balanced", random_state=RNG))])
    ext.fit(Xd[m_tr], fx.y.values[m_tr])
    s_ext = ext.predict_proba(Xd[m_te])[:, 1]
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    cv_auc = cross_val_score(Pipeline([("sc", StandardScaler()),
                                       ("clf", LogisticRegression(max_iter=4000, class_weight="balanced",
                                                                  random_state=RNG))]),
                             Xd[m_tr], fx.y.values[m_tr],
                             cv=StratifiedKFold(5, shuffle=True, random_state=RNG),
                             scoring="roc_auc").mean()
    res["extended_features"] = {
        "cv_auc_2013J": float(cv_auc),
        "test_auc": float(roc_auc_score(fx.y.values[m_te], s_ext)),
        "test_ap": float(average_precision_score(fx.y.values[m_te], s_ext)),
        "columns": list(Xd.columns),
    }
    res["n_features"] = len(FEATURES)
    res["features"] = FEATURES

    # график 3: перестановочная важность логистической регрессии на валидации
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(models["logreg"], Xval, yval, scoring="roc_auc",
                                n_repeats=20, random_state=RNG)
    imp = sorted(zip(FEATURES, pi.importances_mean), key=lambda x: x[1])
    res["permutation_importance"] = {f: float(v) for f, v in reversed(imp)}
    top = imp[-8:]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.barh([t[0] for t in top], [t[1] for t in top], color="#4c72b0")
    ax.set_xlabel("снижение ROC AUC при перемешивании признака")
    ax.set_title("Важность признаков (логистическая регрессия, валидация 2013J)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/feature_importance.png")
    plt.close(fig)

    with open(f"{OUT}/results.json", "w") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: res[k] for k in ["dataset", "mwu", "split", "thresholds"]}, ensure_ascii=False, indent=2))
    print(json.dumps(res["models"], ensure_ascii=False, indent=2)[:3000])
    print(json.dumps(res["examples"], ensure_ascii=False, indent=2,
                     default=lambda o: o.item() if hasattr(o, "item") else str(o))[:2500])
    return res


if __name__ == "__main__":
    main()
