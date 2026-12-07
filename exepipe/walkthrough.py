"""Human-readable walkthrough: traces, cancellation, and the order table.

Run with ``python3 -m exepipe.walkthrough``.
"""

from __future__ import annotations

from . import scenarios
from .engine import Engine, check_no_dangling


def _run(name: str, label: str, *, cancel_at=None) -> "object":
    build = getattr(scenarios, name)()
    pool = scenarios.rebuild(build)[0]
    queries = scenarios.rebuild(build)[1]
    policy = build[2] if label == "fixed" else build[3]
    eng = Engine(pool, queries, policy, tick_limit=300)
    report = eng.run(cancel_at=cancel_at)
    dangling = check_no_dangling(eng)
    print(f"=== {name} / {label} ===")
    print(f"policy   : {report.policy}")
    print(f"order    : {report.order_text()}")
    print(f"spills   : {len(report.spills)}")
    print(f"final    : memory {report.final['memory_used']} / spill "
          f"{report.final['spill_used']} / live segments "
          f"{report.final['live_segments']}")
    for line in report.event_lines():
        print("  " + line)
    if report.cancellations:
        print("cancellation reports:")
        for rep in report.cancellations:
            print(f"  requested={rep['requested']} cascaded={rep['cascaded']}")
            print(f"  released={rep['released']}")
            print(f"  purged_links={rep['purged_links']}")
    print(f"dangling : {dangling or 'none'}")
    print()
    return report


def main() -> None:
    print("Prefixes: t<number> | event | query | operator | segment/edge | detail\n")
    _run("slow_consumer", "fixed")
    _run("eviction_backlog", "fixed")
    _run("eviction_backlog", "borrow")
    _run("cancel_midway", "fixed", cancel_at={"q1": 5})

    print("=== completion orders, same graph under both policies ===")
    print("(independence rule: q2 is smaller, so it finishes first unless the "
          "policy lets q1 borrow enough to tie or pass it)\n")
    for name in ("slow_consumer", "eviction_backlog", "quota_contention"):
        for label in ("fixed", "borrow"):
            build = getattr(scenarios, name)()
            pool = scenarios.rebuild(build)[0]
            queries = scenarios.rebuild(build)[1]
            policy = build[2] if label == "fixed" else build[3]
            eng = Engine(pool, queries, policy, tick_limit=300)
            rep = eng.run()
            print(f"  {name:<18} {label:<7} "
                  f"{rep.order_text():<20} spills={len(rep.spills)}")


if __name__ == "__main__":
    main()
