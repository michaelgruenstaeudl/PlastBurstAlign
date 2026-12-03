**[Quick start](#quick-start) · [Compatibility](#compatibility) · [Workflow](#workflow) · [Inputs and outputs](#inputs-and-outputs) · [Documentation](#documentation) · [Benchmarks](#benchmarks) · [Citation and support](#citation-and-support)**

# PlastBurstAlign

PlastBurstAlign is an open-source, modular Python command-line tool for extracting and aligning all coding and noncoding genome regions across thousands of plastid genomes.

[![PyPI version](https://img.shields.io/pypi/v/plastburstalign)](https://pypi.org/project/plastburstalign/)
[![Python versions](https://img.shields.io/pypi/pyversions/plastburstalign)](https://pypi.org/project/plastburstalign/)
[![Tests](https://github.com/michaelgruenstaeudl/PlastBurstAlign/actions/workflows/tests.yaml/badge.svg)](https://github.com/michaelgruenstaeudl/PlastBurstAlign/actions/workflows/tests.yaml)
[![License](https://img.shields.io/github/license/michaelgruenstaeudl/PlastBurstAlign)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/michaelgruenstaeudl/PlastBurstAlign)](https://github.com/michaelgruenstaeudl/PlastBurstAlign)

## Quick start

On Debian 12+ or Ubuntu 24.04+, install Python 3.11 or later, MAFFT, curl for downloading the dataset, and tar for unpacking it. Then create a virtual environment and install PlastBurstAlign:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip mafft curl tar
python3 --version
python3 -m venv pba-env
source pba-env/bin/activate
python -m pip install plastburstalign==1.5
```

![Plastid genomes grouped into markers and aligned](docs/plastburstalign_workflow_cartoon_v1.svg)

In the same directory, download the [53-angiosperm example dataset](https://zenodo.org/records/17137737/files/benchmark_ZhangNNEtAl2025_53angiosperms.tar.gz?download=1) (4.8 MB), unpack it, and align its coding sequences using two threads:

```bash
curl -fL "https://zenodo.org/records/17137737/files/benchmark_ZhangNNEtAl2025_53angiosperms.tar.gz?download=1" -o plastomes.tar.gz
tar -xzf plastomes.tar.gz
plastburstalign -i benchmark_ZhangNNEtAl2025_53angiosperms -o pba-output -s cds -a mafft -n 2 -c
```

The example produces files such as:

```text
pba-output/fasta/nucl_accD.aligned.fasta  # one gene
pba-output/nucl_80concat.aligned.fasta    # concatenated markers
```

The number in the concatenated filename reflects the number of successfully aligned markers and may vary. A concatenated NEXUS file is also written in `pba-output/`.

## Compatibility

PlastBurstAlign runs from the command line and has been tested in Linux, macOS, and Windows shells. CI covers Linux and macOS. The [GitHub Wiki](https://github.com/michaelgruenstaeudl/PlastBurstAlign/wiki) documents installation, inputs and outputs, and command-line options.

## Workflow


```mermaid
flowchart LR
    A["Annotated plastid genomes<br/>GenBank flatfiles"] --> B["Extract and filter regions<br/>Group by matching marker name"]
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
