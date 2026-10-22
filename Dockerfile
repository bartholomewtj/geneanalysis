# Linux runtime for the pipeline.
#
# This exists because pysam has no Windows wheel and does not build there, and
# every stage imports it transitively — so on Windows the container is the only
# way to run anything. It is equally useful on Linux for a pinned environment.
#
# Deliberately no `COPY data/` or `COPY results/`: the raw export and every
# derived artifact stay on the host and arrive by bind mount. Baking a genome
# into an image layer would put it anywhere the image is later pushed, and
# deleting the file in a later layer would not remove it from the history.
FROM python:3.13-slim

# bcftools/tabix: htslib CLI used around the imputation stage.
# default-jre-headless: Beagle and bref3 are JARs.
# unzip/curl: scripts/fetch_reference_data.py unpacks the genetic maps.
# git: yhaplo is a GitHub tag, not a PyPI wheel, so `uv sync --extra yhaplo`
# needs it at build time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        bcftools \
        tabix \
        default-jre-headless \
        curl \
        unzip \
        ca-certificates \
        git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first, so editing source does not invalidate the install layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra yhaplo

COPY src/ src/
COPY scripts/ scripts/
COPY tests/ tests/
# The single vetted synthetic demo export, named explicitly rather than
# COPY examples/ -- the tests read it, so it has to be in the image, but
# examples/ is exactly where a user following the demo pattern will park a
# real export, and a directory COPY would bake that into a layer. See the
# note above about never baking a genome into a layer; .dockerignore
# excludes the rest of examples/ from the build context for the same reason.
COPY examples/demo-sample.txt examples/demo-sample.txt
RUN uv sync --frozen --extra yhaplo

ENV PATH="/app/.venv/bin:$PATH" \
    GENE_ANALYSER_DATA_DIR=/app/data \
    GENE_ANALYSER_RESULTS_DIR=/app/results \
    GENE_ANALYSER_BEAGLE_JAR=/app/data/jars/beagle.jar \
    GENE_ANALYSER_BREF3_JAR=/app/data/jars/bref3.jar \
    GENE_ANALYSER_HAPLOGREP_JAR=/app/data/jars/haplogrep3/haplogrep3.jar

ENTRYPOINT ["gene-analyser"]
