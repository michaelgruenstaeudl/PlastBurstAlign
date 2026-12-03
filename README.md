**[Quick start](#-quick-start) · [Compatibility](#-compatibility) · [Workflow](#-workflow) · [Inputs and outputs](#-inputs-and-outputs) · [Documentation](#-documentation) · [Benchmarks](#-benchmarks) · [Citation and support](#-citation-and-support)**

# PlastBurstAlign

PlastBurstAlign is an open-source, modular Python command-line tool for extracting and aligning all coding and noncoding genome regions across thousands of plastid genomes.

[![PyPI version](https://img.shields.io/pypi/v/plastburstalign)](https://pypi.org/project/plastburstalign/)
[![Python versions](https://img.shields.io/pypi/pyversions/plastburstalign)](https://pypi.org/project/plastburstalign/)
[![Tests](https://github.com/michaelgruenstaeudl/PlastBurstAlign/actions/workflows/tests.yaml/badge.svg)](https://github.com/michaelgruenstaeudl/PlastBurstAlign/actions/workflows/tests.yaml)
[![License](https://img.shields.io/github/license/michaelgruenstaeudl/PlastBurstAlign)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/michaelgruenstaeudl/PlastBurstAlign)](https://github.com/michaelgruenstaeudl/PlastBurstAlign)

## :rocket: Quick start

On Debian 12+ or Ubuntu 24.04+, install Python 3.11 or later, MAFFT, curl for downloading the dataset, and tar for unpacking it. Then create a virtual environment and install PlastBurstAlign:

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

![Plastid genomes grouped into markers and aligned](docs/plastburstalign_workflow_cartoon.svg)

The example produces files such as:

```text
pba-output/fasta/nucl_accD.aligned.fasta  # alignment of one gene
pba-output/nucl_80concat.aligned.fasta    # concatenated alignments of all genes
```

A concatenated NEXUS file is also written in `pba-output/`.

> [!TIP]
> Use a separate output directory for each run. The number in the concatenated filename reflects the number of successfully aligned markers and may vary.

## :computer: Compatibility

PlastBurstAlign runs from the command line and has been tested in Linux, macOS, and Windows shells. The [GitHub Wiki](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki) documents installation, inputs and outputs, and command-line options.

## :arrows_counterclockwise: Workflow


```mermaid
flowchart LR
    A["Annotated plastid genomes<br/>(GenBank flatfiles)"]
    A --> B1["Extract from<br/>genome 1"]
    A --> B2["Extract from<br/>genome 2"]
    A --> B3["Extract from<br/> genome x"]
    B1 --> C["Filter/Group markers by<br/>matching name"]
    B2 --> C
    B3 --> C
    C ==> D1["Align marker 1"]
    C ==> D2["Align marker 2"]
    C ==> D3["Align marker y"]
    D1 ==> E["Writing alignments<br/>(FASTA)"]
    D2 ==> E
    D3 ==> E
    E --> F["Optional concatenation<br/>(FASTA and NEXUS)"]
```

## :file_folder: Inputs and outputs

**Input:** An input directory containing the annotated plastid genomes in GenBank flatfile format, one per genome, with features such as CDS or gene annotations. Files must be directly in that directory; the default extension is `.gb` (use `-f .gbk` for `.gbk`). Choose coding sequences (`cds`), introns (`int`), intergenic spacers (`igs`), or annotated RNA genes (`rna`) for extraction.

**Output:** FASTA-formatted nucleotide alignments for individual markers in the `fasta/` subdirectory. With `-c`, successful alignments are concatenated into a single FASTA and NEXUS file in the output directory.

## :books: Documentation

- [Alternative installation methods](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Installation)
- [Command-line options and examples](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Command%E2%80%90line-parameters)
- [Custom alignment software configuration](config.yaml) and [YAML configuration guidance](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Command%E2%80%90line-parameters#yaml-configuration-and-help)
- [Python API](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki/Using-PlastBurstAlign-directly-in-Python)

## :chart_with_upwards_trend: Benchmarks

Example 1: On a standard workstation, the extraction and alignment of all coding sequences from **2,585 angiosperm plastomes** ([Yang et al. 2022](https://doi.org/10.3389/fpls.2022.808156)) on 4 CPU threads took **2.9 minutes wall-clock time** (2 minutes 53.70 seconds). 

Example 2: On a standard workstation, extraction and alignment of all introns from **13,724 angiosperm plastomes** ([Zhang et al. 2025](https://doi.org/10.1016/j.pld.2025.05.005)) on 8 CPU threads took **4.4 minutes wall-clock time** (4 minutes 24.37 seconds).

## :speech_balloon: Citation and support

Please cite the software as: **Hamitouche, T. and Weber, A. and Gruenstaeudl, M. PlastBurstAlign, version 1.5.** See [CITATION.cff](CITATION.cff) for citation metadata.

PlastBurstAlign is distributed under the [BSD 3-Clause license](LICENSE). For questions, bug reports, or feature requests, open a [GitHub issue](https://github.com/michaelgruenstaeudl/PlastBurstAlign/issues).
