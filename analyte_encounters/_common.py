"""Shared registration keys and the exact archived CSV serialization."""

import csv
import gzip
import io

FILMS = ("chloroform", "acetone", "thf", "ethanol")
DRUGS = ("Methamphetamine HCl", "Ketamine HCl", "MDMA HCl", "Amphetamine sulfate")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, delimiter=","):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def encode(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")
