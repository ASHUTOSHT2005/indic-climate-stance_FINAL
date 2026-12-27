"""Shared checks for the bilingual training and export commands."""

import unicodedata

from sklearn.model_selection import GroupShuffleSplit


def prepare(frame):
    df = frame.copy().fillna("")
    df["clean_text"] = df["clean_text"].map(
        lambda text: " ".join(unicodedata.normalize("NFKC", str(text)).split())
    )
    mask = df.clean_text.str.contains(r"(?i)^sample\s+(?:pro|neutral|anti)\s+article\b")
    for col in (
        "label_method",
        "source_type",
        "source_name",
        "translation_status",
        "annotation_level",
        "id",
    ):
        if col in df:
            mask |= (
                df[col]
                .astype(str)
                .str.contains(r"(?i)^(?:sample[_ ]|synthetic|targeted|template)")
            )
    df = df[~mask & df.clean_text.ne("")].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError("No non-synthetic examples remain.")
    df["_key"] = df.clean_text.str.casefold()
    if df.groupby("_key").label.nunique().max() > 1:
        raise ValueError(
            "Conflicting labels on identical texts. Review before training."
        )

    # Join all connected groups before removing duplicates. A record can bridge
    # multiple near-duplicate clusters or share a source with another record.
    parent = list(range(len(df)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for i, row in enumerate(df.to_dict("records")):
        for name in ("_key", "duplicate_group", "group_id", "article_id", "source_url"):
            raw = str(row.get(name, "")).strip()
            for key in raw.split(";") if name == "duplicate_group" else [raw]:
                if key.strip():
                    other = seen.setdefault((name, key.strip()), i)
                    parent[root(i)] = root(other)
    df["split_group"] = [root(i) for i in range(len(df))]
    return df.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)


def split_groups(df, seed, fraction=0.2):
    """Pick a deterministic group split close to the language and class proportions."""
    groups = df.split_group
    if groups.nunique() < 2:
        raise ValueError("Need at least two independent groups.")
    strata = df.label.astype(str)
    if "language" in df:
        strata = df.language.astype(str) + "-" + strata
    target = strata.value_counts(normalize=True)

    def score(pair):
        train, val = pair
        dist = (
            strata.iloc[val]
            .value_counts(normalize=True)
            .reindex(target.index, fill_value=0)
        )
        missing = len(target) - strata.iloc[train].nunique()
        return (
            missing * 10
            + (dist - target).abs().sum()
            + abs(len(val) / len(df) - fraction)
        )

    splits = GroupShuffleSplit(n_splits=128, test_size=fraction, random_state=seed)
    train, val = min(splits.split(df, groups=groups), key=score)
    return df.iloc[train].copy(), df.iloc[val].copy()
