"""Where the data comes from, pinned so that every run sees the same bytes."""

COLD_REPO = "harvard-lil/cold-cases"
COLD_REVISION = "5d8d0d8457ef63b6463af9737da21d3badd924ad"
COLD_LISTING = f"https://huggingface.co/api/datasets/{COLD_REPO}/tree/{COLD_REVISION}"
COLD_FILE = f"https://huggingface.co/datasets/{COLD_REPO}/resolve/{COLD_REVISION}/{{path}}"
COURT = "Supreme Court of the United States"

# The Supreme Court Database. Treated as CC BY-NC, so it is downloaded and never committed.
# If a link stops working, get the "Organized by Supreme Court Citation" CSV from the page.
SCDB_FILES = {
    "modern": {
        "page": "https://scdb.la.psu.edu/data/2026-release-01/",
        "url": "https://scdb.la.psu.edu/?jet_download=69e2a3e7da8f9782e65de282ff4742e4116bae7e",
        "sha256": "4d8f34d56363f8c140917bb556c530ee120aaaed6ed564a27866c0e5155e73f7",
    },
    "legacy": {
        "page": "https://scdb.la.psu.edu/data/scdb-legacy-07/",
        "url": "https://scdb.la.psu.edu/?jet_download=d470117951f58ce1b30f87c2fc242335903ee5b4",
        "sha256": "ee7759bc96253992d3749f6ba144d00810f63f424b43bf096f9d0b55551da420",
    },
}

# The first release covers decisions through the October 2019 term.
CUTOFF = "2020-07-31"
