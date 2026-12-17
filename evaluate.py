"""Gold SQL runs only against disposable synthetic data."""
import argparse
import time

from db import demo, propose
from rag import Retriever, catalog, embed

CASES = [
    ("Average cholesterol by sex", "heart_data", "SELECT Sex, AVG(Cholesterol) FROM heart_data GROUP BY Sex"),
    ("Maximum resting blood pressure", "heart_data", "SELECT MAX(RestingBP) FROM heart_data"),
    ("Average glucose by outcome", "diabetes_data", "SELECT Outcome, AVG(Glucose) FROM diabetes_data GROUP BY Outcome"),
    ("Minimum body mass index", "diabetes_data", "SELECT MIN(BMI) FROM diabetes_data"),
    ("Average waiting time by department", "visits", "SELECT Department, AVG(WaitMinutes) FROM visits GROUP BY Department"),
    ("Total visit cost in euros", "visits", "SELECT SUM(CostEUR) FROM visits"),
    ("Total stock by category", "pharmacy", "SELECT Category, SUM(Stock) FROM pharmacy GROUP BY Category"),
    ("Maximum unit price in euros", "pharmacy", "SELECT MAX(PriceEUR) FROM pharmacy"),
]


def measure(mode, live):
    retriever = Retriever(catalog(), None if mode == "bm25" else embed)
    conn = demo()
    ranks, valid, correct = [], 0, 0
    start = time.perf_counter()
    for question, table, gold in CASES:
        names = [name for name, _ in retriever.search(question, mode)]
        ranks.append(names.index(table) + 1 if table in names else float("inf"))
        if live:
            try:
                plan, _ = propose(question, retriever, mode)
                actual = sorted(conn.execute(plan.sql).fetchall())
                valid += 1
                correct += plan.table == table and actual == sorted(conn.execute(gold).fetchall())
                print(question, plan.sql)
            except ValueError:
                print(question, "invalid or refused")
    conn.close()
    n = len(CASES)
    print(mode, "Recall@2", sum(r <= 2 for r in ranks)/n, "MRR", sum(1/r for r in ranks)/n)
    if live:
        print("Executable", valid/n, "Execution accuracy", correct/n)
    print("Elapsed seconds", round(time.perf_counter() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid", "all"], default="bm25")
    args = parser.parse_args()
    for mode in (["bm25", "dense", "hybrid"] if args.mode == "all" else [args.mode]):
        measure(mode, args.live)
