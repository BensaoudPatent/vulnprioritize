"""Train the hybrid category classifier on the annotated set."""

import pandas as pd
from vulnprioritize.features.category import CategoryClassifier


def main():
    ann_path = "data/annotated.parquet"
    ann = pd.read_parquet(ann_path)
    clf = CategoryClassifier(mu=0.55).fit(ann, ann["category"])
    # Persist a report (macro-F1 etc.) for the manuscript's Table VII
    from sklearn.metrics import classification_report
    pred = clf.predict(ann)
    report = classification_report(ann["category"], pred, zero_division=0)
    print(report)
    with open("results/category_report.txt", "w") as f:
        f.write(report)


if __name__ == "__main__":
    main()