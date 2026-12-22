"""Refresh the editable Phase 3 report and its bundled evidence from a benchmark run."""

import csv
import json
from html import escape
from pathlib import Path
from shutil import copy2

import io_part

TASKS = {"pickup_wait": "انتظار تا سوارشدن", "earnings": "نرخ پرداخت"}
UNITS = {"pickup_wait": "دقیقه", "earnings": "دلار بر ساعت"}
MODELS = {
    "historical_median": "Historical median",
    "prior_year_mean": "Prior-year mean",
    "ridge": "Ridge",
    "hist_gradient_boosting": "Histogram boosting",
    "boosting_without_zone": "Boosting without zone",
}
SPLITS = {"train": "آموزش", "validation": "اعتبارسنجی", "test": "آزمون"}


def ltr(value: object) -> str:
    return f'<bdi dir="ltr">{escape(str(value))}</bdi>'


def table(caption: str, headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{column}</th>" for column in headers)
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><caption>{caption}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def number(value: float | None) -> str:
    return ltr("—" if value is None else f"{value:.3f}")


def build_report(benchmark_path: Path, report_dir: Path, assets_dir: Path) -> Path:
    """Write the editable report and copy its evidence and font assets."""
    run_dir = benchmark_path.parent
    evidence = report_dir / "requirements"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    template = (assets_dir / "report_template.html").read_text(encoding="utf-8")
    coverage, trials, comparisons, subgroups, comments = [], [], [], [], []
    for (task, title), test_table, subgroup_table in zip(TASKS.items(), ("۳", "۴"), ("۵", "۶"), strict=True):
        selection = benchmark["selection"][task]
        selected = selection["selected"]
        rows = []
        for split, label in SPLITS.items():
            if split == "train":
                audit = selection["training_eligibility"]
            else:
                report = benchmark[split][task]
                audit = report["eligibility"]
                for name, metrics in report["metrics"].items():
                    model_label = ltr(MODELS[name])
                    if name == selected:
                        model_label = f"<strong>{model_label}</strong>"
                    rows.append([
                        label, model_label, number(metrics["mae"]), number(metrics["rmse"]), number(metrics["r2"]),
                    ])
            coverage.append([title, label, *(ltr(f"{audit[key]:,}") for key in ("raw_rows", "eligible_trips", "examples"))])
        comparisons.append(table(
            f"جدول {test_table}. نتایج {title} ({UNITS[task]})",
            ["بازه", "مدل", "MAE", "RMSE", "R²"], rows,
        ))
        for trial in selection["trials"]:
            params = " ".join(ltr(f"{key}={value}") for key, value in trial.items() if key not in ("family", "validation_mae"))
            trials.append([title, ltr(MODELS[trial["family"]]), params, number(trial["validation_mae"])])

        test = benchmark["test"][task]
        metrics = test["metrics"][selected]
        delta = metrics["mae"] - test["metrics"][selection["baseline"]]["mae"]
        day_ci = test["bootstrap"]["mae_95_percent"][selected]
        week_ci = test["week_bootstrap"]["selected_minus_baseline_mae_95_percent"]
        difference_phrase = "کاهش" if delta < 0 else "افزایش"
        comments.append(
            f"<p>در {title}، مدل منتخب {ltr(MODELS[selected])} بود. خطای آزمون {number(metrics['mae'])} "
            f"{UNITS[task]} و بازهٔ روزانهٔ ۹۵ درصدی آن {ltr(f'[{day_ci[0]:.3f}, {day_ci[1]:.3f}]')} بود. "
            f"این خطا نسبت به مبنا {number(abs(delta))} {UNITS[task]} {difference_phrase} داشت. "
            f"بازهٔ اختلاف جفت‌شده با بلوک هفتگی {ltr(f'[{week_ci[0]:.3f}, {week_ci[1]:.3f}]')} بود. "
            f"میانگین خطای علامت‌دار {number(metrics['mean_error'])} بود.</p>"
        )
        with (run_dir / task / "test_subgroups.csv").open(newline="", encoding="utf-8") as file:
            groups = list(csv.DictReader(file))
        subgroup_rows = []
        for group, label in (("zone", "ناحیه"), ("hour", "ساعت"), ("trip_support", "تعداد سفر در ساعت‌ناحیه")):
            matching = [row for row in groups if row["group"] == group]
            matching.sort(key=lambda row: -int(row["examples"]))
            chosen = matching if group == "trip_support" else matching[:3]
            for row in chosen:
                subgroup_rows.append([
                    label, ltr(row["value"]), ltr(f'{int(row["examples"]):,}'), number(float(row[selected])),
                ])
        subgroups.append(table(
            f"جدول {subgroup_table}. خطای {title} در زیرگروه‌ها ({UNITS[task]})",
            ["گروه", "مقدار", "تعداد", "MAE مدل منتخب"], subgroup_rows,
        ))
        busiest = sorted((row for row in groups if row["group"] == "zone"),
                         key=lambda row: -int(row["examples"]))[:3]
        high, low = max(busiest, key=lambda row: float(row[selected])), min(busiest, key=lambda row: float(row[selected]))
        subgroups.append(
            f"<p>در سه ناحیهٔ پرتعداد آزمون {title}، خطا از {number(float(low[selected]))} در ناحیهٔ "
            f"{ltr(low['value'])} تا {number(float(high[selected]))} در ناحیهٔ {ltr(high['value'])} "
            f"{UNITS[task]} تغییر کرد.</p>"
        )
        one_trip = next((row for row in groups if row["group"] == "trip_support" and row["value"] == "1"), None)
        if one_trip:
            percentage = int(one_trip["examples"]) / test["eligibility"]["examples"] * 100
            comments.append(
                f"<p>در آزمون نرخ پرداخت، {ltr(f'{percentage:.1f}%')} از ساعت‌ناحیه‌ها یک سفر داشتند. "
                "برش کسری مقدار چنین گروهی را تغییر نمی‌دهد. نتیجهٔ نرخ به ساعت‌ناحیه‌های دارای "
                "سفر واجد شرایط در نمونه مربوط است.</p>"
            )
            stronger_support = next((row for row in groups if row["group"] == "trip_support" and row["value"] == "6+"), None)
            if stronger_support:
                subgroups.append(
                    f"<p>خطای نرخ در ساعت‌ناحیه‌های تک‌سفر {number(float(one_trip[selected]))} و "
                    f"در ساعت‌ناحیه‌های دارای دست‌کم شش سفر {number(float(stronger_support[selected]))} "
                    "دلار بر ساعت بود. پشتیبانی نمونه در تفسیر این اختلاف اهمیت دارد.</p>"
                )

    wait = benchmark["test"]["pickup_wait"]["metrics"]
    zone_gain = wait["boosting_without_zone"]["mae"] - wait["hist_gradient_boosting"]["mae"]
    zone_text = "کاهش" if zone_gain >= 0 else "افزایش"
    comments.append(
        f"<p>در مقایسهٔ درخت تقویت‌شده با تنظیم یکسان، افزودن ناحیهٔ ثبت‌شده باعث {zone_text} "
        f"{number(abs(zone_gain))} دقیقه‌ای خطای انتظار شد. این مقایسه روی همان نمونه‌های آزمون انجام شد.</p>"
    )
    train_eda = json.loads((run_dir / "earnings" / "exploration.json").read_text(encoding="utf-8"))
    exploration = (
        f"برای بررسی یک مکان و زمان، پرترددترین ناحیهٔ آموزشی "
        f"{ltr(train_eda['zone_name'])} ({ltr(train_eda['zone'])}) در ساعت "
        f"{ltr(f'{train_eda['hour']:02d}:00')} انتخاب شد. در {ltr(train_eda['zone_hours'])} ساعت‌ناحیه، "
        f"میانه {number(train_eda['distribution_median'])} و دامنه از {number(train_eda['distribution_min'])} "
        f"تا {number(train_eda['distribution_max'])} دلار بر ساعت بود."
    )
    selected_wait = benchmark["test"]["pickup_wait"]["selected"]
    selected_earnings = benchmark["test"]["earnings"]["selected"]
    headline = (
        f"خطای مطلق میانگین آزمون برای انتظار {number(wait[selected_wait]['mae'])} دقیقه و برای نرخ پرداخت "
        f"{number(benchmark['test']['earnings']['metrics'][selected_earnings]['mae'])} دلار بر ساعت بود."
    )
    sections = {
        "headline": headline,
        "coverage_table": table("جدول ۱. اندازهٔ دادهٔ هر بازه",
                                ["مسئله", "بازه", "سفر خام", "سفر واجد شرایط", "نمونهٔ مدل"], coverage),
        "trial_table": table("جدول ۲. فضای جست‌وجو و خطای اعتبارسنجی",
                             ["مسئله", "خانواده", "تنظیم", "MAE اعتبارسنجی"], trials),
        "metric_tables": "".join(comparisons),
        "interpretation": "".join(comments),
        "subgroup_tables": "".join(subgroups),
        "exploration_text": exploration,
    }
    for name, rendered in sections.items():
        template = template.replace("{{" + name + "}}", rendered)
    for source in (
        benchmark_path,
        run_dir / "earnings" / "earnings_training_distribution.png",
        run_dir / "earnings" / "earnings_training_heatmaps.png",
        assets_dir / "NotoNaskhArabic.ttf",
        assets_dir / "NotoNaskhArabic-OFL.txt",
    ):
        with io_part.atomic_output_path(evidence / source.name) as staged:
            copy2(source, staged)
    path = report_dir / "report.html"
    with io_part.atomic_output_path(path) as staged:
        staged.write_text(template, encoding="utf-8")
    return path
