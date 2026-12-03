# PlastBurstAlign

Extract and align homologous coding and noncoding regions from annotated plastid genomes for phylogenomic analysis.

**[Quick start](#quick-start) · [Documentation](#documentation) · [Benchmarks](#benchmarks)**

[![PyPI version](https://img.shields.io/pypi/v/plastburstalign)](https://pypi.org/project/plastburstalign/)
[![Python versions](https://img.shields.io/pypi/pyversions/plastburstalign)](https://pypi.org/project/plastburstalign/)
[![Tests](https://github.com/michaelgruenstaeudl/PlastBurstAlign/actions/workflows/tests.yaml/badge.svg)](https://github.com/michaelgruenstaeudl/PlastBurstAlign/actions/workflows/tests.yaml)
[![License](https://img.shields.io/github/license/michaelgruenstaeudl/PlastBurstAlign)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/michaelgruenstaeudl/PlastBurstAlign)](https://github.com/michaelgruenstaeudl/PlastBurstAlign)

## Quick start

On Debian 12+ or Ubuntu 24.04+, install Python 3.11 or later, MAFFT, and the download tools. Then create a virtual environment and install PlastBurstAlign:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip mafft curl tar
python3 --version
python3 -m venv pba-env
source pba-env/bin/activate
python -m pip install plastburstalign==1.5
```

In the same directory, download the [53-angiosperm example dataset](https://zenodo.org/records/17137737/files/benchmark_ZhangNNEtAl2025_53angiosperms.tar.gz?download=1) (4.8 MB), unpack it, and align its coding sequences using two threads:

```bash
curl -fL "https://zenodo.org/records/17137737/files/benchmark_ZhangNNEtAl2025_53angiosperms.tar.gz?download=1" -o plastomes.tar.gz
tar -xzf plastomes.tar.gz
plastburstalign -i benchmark_ZhangNNEtAl2025_53angiosperms -o pba-output -s cds -a mafft -n 2 -c
```

Look in `pba-output/fasta/` for per-gene nucleotide alignments named `nucl_<gene>.aligned.fasta`. The concatenated FASTA is `pba-output/nucl_<N>concat.aligned.fasta`, where `<N>` is the number of successfully aligned markers. A concatenated NEXUS file is also written in `pba-output/`.

## Workflow

```mermaid
flowchart LR
    A["Annotated plastid genomes<br/>GenBank flatfiles"] --> B["Extract and filter<br/>homologous regions"]
    B --> C["Align markers<br/>e.g. with MAFFT"]
    C --> D["Per-marker FASTA alignments"]
    C --> E["Optional concatenated alignment<br/>FASTA and NEXUS"]
```

## Inputs and outputs

**Input:** An input directory containing annotated plastid genome GenBank flatfiles, one per genome, with features such as CDS or gene annotations. Files must be directly in that directory; the default extension is `.gb` (use `-f .gbk` for `.gbk`). Choose coding sequences (`cds`), introns (`int`), intergenic spacers (`igs`), or annotated RNA genes (`rna`).

**Output:** FASTA-formatted nucleotide alignments for individual markers in the `fasta/` subdirectory. With `-c`, successful alignments are also concatenated into FASTA and NEXUS files in the output directory. CDS are aligned as translated proteins and back-translated to nucleotides.

## Documentation

- [Alternative installation methods](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Installation)
- [Command-line options and examples](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Command%E2%80%90line-parameters)
- [Custom alignment software configuration](config.yaml) and [YAML configuration guidance](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Command%E2%80%90line-parameters#yaml-configuration-and-help)
- [Python API](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Using-PlastBurstAlign-directly-in-Python)

## Benchmarks

In one workstation run, **2,585 angiosperm plastomes** (Yang et al. 2022), **coding sequences**, and **4 threads** took **2.9 minutes wall-clock time** (2 minutes 53.70 seconds). This is a single reported measurement, not a comparison with other tools; runtime depends on the system and settings.

See the [workstation benchmark data](https://github.com/thanina-hamitouche/Paper_Plastburstalign_Figures/blob/main/input_data/DATA_Benchmarking_on_Workstation__2026_11_24.csv), [full results table](https://github.com/thanina-hamitouche/Paper_Plastburstalign_Figures/blob/main/TBL_Table1_Runtime_by_threads/table_strong_scaling.md), and [benchmarking documentation](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Benchmarking). The available results do not specify the workstation hardware or all run settings.

## Citation and support

Please cite the software as: **Hamitouche, T. and Weber, A. and Gruenstaeudl, M. PlastBurstAlign, version 1.5.** See [CITATION.cff](CITATION.cff) for citation metadata.

PlastBurstAlign is distributed under the [BSD 3-Clause license](LICENSE). For questions, bug reports, or feature requests, open a [GitHub issue](https://github.com/michaelgruenstaeudl/PlastBurstAlign/issues).
