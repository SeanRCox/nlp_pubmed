"""Phase 5: draws a fixed random sample of colon cancer abstracts from PubMed.

PubMed returns at most 10,000 IDs per search, so this searches one publication
year at a time (2000 to 2027) and collects every matching PMID. It then picks 300
at random with a fixed seed, downloads their titles and abstracts, and keeps the
first 200 that have an abstract. Writes data/colon/colon_sample.csv.

Needs internet access to NCBI (eutils.ncbi.nlm.nih.gov). Run it on your own
machine, not in the sandbox."""
import random
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

TOPIC = '"colonic neoplasms"[MeSH Terms]'
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
SEED = 6900
DRAW = 2100
KEEP = 2000
OUT = Path("data/colon/colon_sample.csv")


def get(url):
    time.sleep(0.4)
    with urllib.request.urlopen(url) as resp:
        return resp.read()


def all_pmids():
    pmids = []
    for year in range(2000, 2028):
        term = f'{TOPIC} AND ("{year}/01/01"[dp] : "{year}/12/31"[dp])'
        params = urllib.parse.urlencode({"db": "pubmed", "term": term, "retmax": 10000, "retmode": "xml"})
        root = ET.fromstring(get(f"{EUTILS}/esearch.fcgi?{params}"))
        pmids += [el.text for el in root.iter("Id")]
    return pmids


def fetch_records(pmids):
    rows = []
    for start in range(0, len(pmids), 100):
        batch = pmids[start:start + 100]
        params = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(batch), "retmode": "xml"})
        root = ET.fromstring(get(f"{EUTILS}/efetch.fcgi?{params}"))
        for article in root.iter("PubmedArticle"):
            pmid = article.findtext(".//PMID")
            title = "".join(article.find(".//ArticleTitle").itertext())
            parts = article.findall(".//Abstract/AbstractText")
            abstract = " ".join("".join(p.itertext()) for p in parts)
            year = article.findtext(".//PubDate/Year") or ""
            rows.append({"pmid": pmid, "year": year, "title": title, "abstract": abstract})
    return rows


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    pmids = all_pmids()
    drawn = random.Random(SEED).sample(pmids, min(DRAW, len(pmids)))

    rows = [r for r in fetch_records(drawn) if r["abstract"].strip()][:KEEP]
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()