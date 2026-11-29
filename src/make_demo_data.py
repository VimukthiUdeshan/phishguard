"""Tiny SYNTHETIC datasets so you can smoke-test the whole pipeline in seconds.
Never report metrics from this data on your CV."""
import random
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
random.seed(0)
W = ["shop", "news", "garden", "travel", "music", "school", "photo", "book", "cloud", "game"]
KW = ["login", "verify", "secure", "account", "update", "paypal", "bank", "confirm"]


def legit():
    return f"{random.choice(['www.', ''])}{random.choice(W)}{random.choice(W)}.com/{random.choice(W)}/{random.choice(W)}.html"


def phish():
    h = random.choice([f"{random.choice(KW)}-{random.choice(KW)}.{random.choice(W)}.xyz",
                       ".".join(str(random.randint(1, 250)) for _ in range(4))])
    return f"{h}/{random.choice(KW)}/index.php?id={random.randint(1000, 99999)}&session={random.getrandbits(40):x}"


def main():
    rows = [(legit(), "good") for _ in range(1500)] + [(phish(), "bad") for _ in range(1500)]
    pd.DataFrame(rows, columns=["URL", "Label"]).sample(frac=1, random_state=0).to_csv(
        RAW / "phishing_site_urls.csv", index=False)
    spam = ["WINNER! Claim your free prize now call {n}", "URGENT! You won a ${n} bonus, text YES to claim",
            "Free entry in weekly competition, text WIN to {n}"]
    ham = ["Are we meeting at {n} pm tomorrow?", "Ok see you at home later", "Can you send me the notes from class {n}"]
    lines = [f"spam\t{random.choice(spam).format(n=random.randint(100, 99999))}" for _ in range(600)]
    lines += [f"ham\t{random.choice(ham).format(n=random.randint(1, 12))}" for _ in range(1400)]
    random.shuffle(lines)
    (RAW / "SMSSpamCollection").write_text("\n".join(lines))
    print("Demo data written to", RAW)


if __name__ == "__main__":
    main()
